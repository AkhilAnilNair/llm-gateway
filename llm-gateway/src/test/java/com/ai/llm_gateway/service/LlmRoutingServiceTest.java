package com.ai.llm_gateway.service;

import com.ai.llm_gateway.dto.ChatCompletionRequest;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.core.io.buffer.DataBufferUtils;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.codec.HttpMessageWriter;
import org.springframework.http.server.reactive.ServerHttpRequest;
import org.springframework.mock.http.client.reactive.MockClientHttpRequest;
import org.springframework.web.reactive.function.BodyInserter;
import org.springframework.web.reactive.function.client.ClientRequest;
import org.springframework.web.reactive.function.client.ClientResponse;
import org.springframework.web.reactive.function.client.ExchangeFunction;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;
import reactor.test.StepVerifier;

import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.AdditionalMatchers.aryEq;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.timeout;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class LlmRoutingServiceTest {

    private final ObjectMapper objectMapper = new ObjectMapper();
    private MeterRegistry meterRegistry;
    private SemanticCacheService semanticCacheService;
    private final float[] dummyEmbedding = new float[]{0.1f, 0.2f, 0.3f};

    @BeforeEach
    void setUp() {
        meterRegistry = new SimpleMeterRegistry();
        semanticCacheService = mock(SemanticCacheService.class);
        when(semanticCacheService.lookup(anyString(), any()))
                .thenReturn(new SemanticCacheService.CacheLookupResult(false, null, dummyEmbedding, 0.0));
    }

    @Test
    void strongTierCacheMissRoutesToGeminiWithReasoningEffortAndStoresInCache() throws Exception {
        AtomicReference<String> capturedBody = new AtomicReference<>();
        AtomicReference<String> capturedAuth = new AtomicReference<>();

        ExchangeFunction geminiExchange = request -> {
            capturedBody.set(extractBody(request));
            capturedAuth.set(request.headers().getFirst(HttpHeaders.AUTHORIZATION));
            return Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header(HttpHeaders.CONTENT_TYPE, MediaType.TEXT_EVENT_STREAM_VALUE)
                    .body("data: {\"choices\":[{\"delta\":{\"content\":\"Paxos \"}}]}\n\n"
                            + "data: {\"choices\":[{\"delta\":{\"content\":\"consensus\"}}]}\n\n"
                            + "data: [DONE]\n\n")
                    .build());
        };
        ExchangeFunction localExchange = req -> Mono.error(new AssertionError("Unexpected local call"));

        LlmRoutingService service = buildService("test-gemini-key", localExchange, geminiExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "Explain Paxos briefly.")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "strong", null, true))
                .expectNextCount(3)
                .verifyComplete();

        JsonNode jsonBody = objectMapper.readTree(capturedBody.get());
        assertThat(capturedAuth.get()).isEqualTo("Bearer test-gemini-key");
        assertThat(jsonBody.get("model").asText()).isEqualTo("gemini-3.5-flash-lite");
        assertThat(jsonBody.get("reasoning_effort").asText()).isEqualTo("low");
        assertThat(jsonBody.get("stream").asBoolean()).isTrue();
        assertThat(meterRegistry.find("llm.gateway.e2e.latency")
                .tag("node", "cloud-gemini-flash-lite")
                .timer()
                .count()).isEqualTo(1);
        verify(semanticCacheService, timeout(2000))
                .store(eq("Explain Paxos briefly."), aryEq(dummyEmbedding), eq("Paxos consensus"));
    }

    @Test
    void weakTierCacheMissRoutesToLocalWithoutReasoningEffort() throws Exception {
        AtomicReference<String> capturedLocalBody = new AtomicReference<>();

        ExchangeFunction localExchange = request -> {
            capturedLocalBody.set(extractBody(request));
            return Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header(HttpHeaders.CONTENT_TYPE, MediaType.TEXT_EVENT_STREAM_VALUE)
                    .body("data: [DONE]\n\n")
                    .build());
        };
        ExchangeFunction cloudExchange = req -> Mono.error(new AssertionError("Unexpected cloud call"));

        LlmRoutingService service = buildService("test-gemini-key", localExchange, cloudExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "Say hi")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "weak", null, false))
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        JsonNode jsonBody = objectMapper.readTree(capturedLocalBody.get());
        assertThat(jsonBody.get("model").asText()).isEqualTo("qwen2.5:1.5b");
        assertThat(jsonBody.has("reasoning_effort")).isFalse();
        assertThat(meterRegistry.find("llm.gateway.e2e.latency")
                .tag("node", "local-m2-1.5b")
                .timer()
                .count()).isEqualTo(1);
    }

    @Test
    void cacheHitShortCircuitsWithoutCallingCloudOrLocal() throws Exception {
        when(semanticCacheService.lookup(eq("What is TCP?"), eq(0.90)))
                .thenReturn(new SemanticCacheService.CacheLookupResult(true, "Cached TCP reply", dummyEmbedding, 0.97));

        ExchangeFunction localExchange = req -> Mono.error(new AssertionError("Unexpected local call"));
        ExchangeFunction cloudExchange = req -> Mono.error(new AssertionError("Unexpected cloud call"));

        LlmRoutingService service = buildService("", localExchange, cloudExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "What is TCP?")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "strong", 0.90, true))
                .assertNext(sse -> {
                    assertThat(sse.data()).contains("redis-semantic-cache");
                    assertThat(sse.data()).contains("Cached TCP reply");
                })
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        assertThat(meterRegistry.find("llm.gateway.e2e.latency")
                .tag("node", "redis-semantic-cache")
                .timer()
                .count()).isEqualTo(1);
    }

    @Test
    void strongTierCacheMissFailsFastWhenApiKeyIsMissing() {
        ExchangeFunction mockExchange = mock(ExchangeFunction.class);
        ExchangeFunction localExchange = req -> Mono.error(new AssertionError("Unexpected local call"));

        LlmRoutingService service = buildService("  ", localExchange, mockExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "Hello")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "strong", null, false))
                .expectErrorSatisfies(err -> assertThat(err)
                        .isInstanceOf(IllegalStateException.class)
                        .hasMessageContaining("GEMINI_API_KEY"))
                .verify();

        verify(mockExchange, never()).exchange(any());
    }

    @Test
    void downstreamHttpErrorSurfacesStatusAndResponseBody() {
        ExchangeFunction localExchange = req -> Mono.error(new AssertionError("Unexpected local call"));
        ExchangeFunction errorExchange = request -> Mono.just(ClientResponse.create(HttpStatus.UNAUTHORIZED)
                .header(HttpHeaders.CONTENT_TYPE, MediaType.APPLICATION_JSON_VALUE)
                .body("{\"error\":{\"message\":\"API key not valid\"}}")
                .build());

        LlmRoutingService service = buildService("bad-key", localExchange, errorExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "Hello")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "strong", null, false))
                .expectErrorSatisfies(err -> assertThat(err)
                        .isInstanceOf(IllegalStateException.class)
                        .hasMessageContaining("HTTP 401")
                        .hasMessageContaining("API key not valid"))
                .verify();
    }

    private LlmRoutingService buildService(
            String apiKey, ExchangeFunction localExchange, ExchangeFunction cloudExchange) {
        WebClient localClient = WebClient.builder()
                .baseUrl("http://localhost:11434/v1")
                .exchangeFunction(localExchange)
                .build();

        WebClient cloudClient = WebClient.builder()
                .baseUrl("https://generativelanguage.googleapis.com/v1beta/openai")
                .defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer " + apiKey)
                .exchangeFunction(cloudExchange)
                .build();

        return new LlmRoutingService(
                localClient,
                cloudClient,
                semanticCacheService,
                meterRegistry,
                "qwen2.5:1.5b",
                "local-m2-1.5b",
                "gemini-3.5-flash-lite",
                "cloud-gemini-flash-lite",
                "low",
                apiKey
        );
    }

    private String extractBody(ClientRequest request) {
        MockClientHttpRequest mockRequest = new MockClientHttpRequest(request.method(), request.url());
        request.body().insert(mockRequest, new BodyInserter.Context() {
            @Override
            public List<HttpMessageWriter<?>> messageWriters() {
                return ExchangeStrategies.withDefaults().messageWriters();
            }

            @Override
            public Optional<ServerHttpRequest> serverRequest() {
                return Optional.empty();
            }

            @Override
            public Map<String, Object> hints() {
                return Collections.emptyMap();
            }
        }).block();

        DataBuffer joined = DataBufferUtils.join(mockRequest.getBody()).block();
        if (joined == null) {
            return "";
        }
        try {
            byte[] bytes = new byte[joined.readableByteCount()];
            joined.read(bytes);
            return new String(bytes, StandardCharsets.UTF_8);
        } finally {
            DataBufferUtils.release(joined);
        }
    }
}
