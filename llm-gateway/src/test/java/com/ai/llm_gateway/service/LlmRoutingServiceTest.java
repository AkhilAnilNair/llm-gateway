package com.ai.llm_gateway.service;

import com.ai.llm_gateway.config.GatewayProperties;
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
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.mock.http.client.reactive.MockClientHttpRequest;
import org.springframework.web.reactive.function.client.ClientRequest;
import org.springframework.web.reactive.function.client.ClientResponse;
import org.springframework.web.reactive.function.client.ExchangeFunction;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.test.StepVerifier;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import static org.assertj.core.api.Assertions.assertThat;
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
    private SemanticCacheService semanticCacheService;
    private ComplexityRouterService complexityRouterService;
    private MeterRegistry meterRegistry;

    @BeforeEach
    void setUp() {
        semanticCacheService = mock(SemanticCacheService.class);
        complexityRouterService = mock(ComplexityRouterService.class);
        meterRegistry = new SimpleMeterRegistry();

        when(semanticCacheService.lookup(anyString(), any()))
                .thenReturn(new SemanticCacheService.CacheLookupResult(false, null, new float[384], 0.0));
    }

    @Test
    void strongTierRoutesToGeminiWithConfiguredModelAndMetricsLabel() throws Exception {
        AtomicReference<ClientRequest> capturedRequest = new AtomicReference<>();
        AtomicReference<String> capturedBody = new AtomicReference<>();

        ExchangeFunction geminiExchange = request -> {
            capturedRequest.set(request);
            capturedBody.set(extractBody(request));
            String ssePayload = """
                    data: {"id":"1","choices":[{"delta":{"content":"Hello "}}]}

                    data: {"id":"2","choices":[{"delta":{"content":"Gemini"}}]}

                    data: [DONE]

                    """;
            return Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header(HttpHeaders.CONTENT_TYPE, MediaType.TEXT_EVENT_STREAM_VALUE)
                    .body(ssePayload)
                    .build());
        };

        LlmRoutingService service = buildService("test-gemini-key", geminiExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                "client-ignored-model",
                List.of(new ChatCompletionRequest.Message("user", "Explain Gemini API")),
                true,
                0.3
        );

        Flux<ServerSentEvent<String>> stream = service.routeAndStream(req, "strong", null, true);

        StepVerifier.create(stream)
                .assertNext(sse -> assertThat(sse.data()).contains("\"Hello \""))
                .assertNext(sse -> assertThat(sse.data()).contains("\"Gemini\""))
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        assertThat(capturedRequest.get().url().toString())
                .isEqualTo("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions");
        assertThat(capturedRequest.get().headers().getFirst(HttpHeaders.AUTHORIZATION))
                .isEqualTo("Bearer test-gemini-key");

        JsonNode jsonBody = objectMapper.readTree(capturedBody.get());
        assertThat(jsonBody.get("model").asText()).isEqualTo("gemini-3.5-flash-lite");
        assertThat(jsonBody.get("reasoning_effort").asText()).isEqualTo("low");
        assertThat(jsonBody.get("stream").asBoolean()).isTrue();

        verify(semanticCacheService, timeout(2000))
                .store(eq("Explain Gemini API"), any(float[].class), eq("Hello Gemini"));

        assertThat(meterRegistry.find("llm.gateway.ttft").tag("node", "cloud-gemini-flash-lite").timer())
                .isNotNull();
        assertThat(meterRegistry.find("llm.gateway.ttft").tag("node", "cloud-groq-70b").timer())
                .isNull();
    }

    @Test
    void strongTierRejectsPlaceholderApiKeyBeforeOutboundCall() {
        ExchangeFunction mockExchange = mock(ExchangeFunction.class);
        LlmRoutingService service = buildService("AIza_your_gemini_key_here", mockExchange);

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
        ExchangeFunction errorExchange = request -> Mono.just(ClientResponse.create(HttpStatus.UNAUTHORIZED)
                .header(HttpHeaders.CONTENT_TYPE, MediaType.APPLICATION_JSON_VALUE)
                .body("{\"error\":{\"message\":\"API key not valid\"}}")
                .build());

        LlmRoutingService service = buildService("bad-key", errorExchange);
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

    @Test
    void autoModeHardPromptRoutesToGemini() throws Exception {
        when(complexityRouterService.scoreComplexity(any())).thenReturn(0.88);
        AtomicReference<String> capturedBody = new AtomicReference<>();

        ExchangeFunction geminiExchange = request -> {
            capturedBody.set(extractBody(request));
            return Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header(HttpHeaders.CONTENT_TYPE, MediaType.TEXT_EVENT_STREAM_VALUE)
                    .body("data: [DONE]\n\n")
                    .build());
        };

        LlmRoutingService service = buildService("test-gemini-key", geminiExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "Prove consensus safety under network partition.")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "auto", null, false))
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        JsonNode jsonBody = objectMapper.readTree(capturedBody.get());
        assertThat(jsonBody.get("model").asText()).isEqualTo("gemini-3.5-flash-lite");
        assertThat(jsonBody.get("reasoning_effort").asText()).isEqualTo("low");
        assertThat(meterRegistry.find("llm.gateway.routing.decisions")
                .tag("reason", "complexity_hard")
                .counter()
                .count()).isEqualTo(1.0);
    }

    @Test
    void weakTierRoutesToLocalWithoutReasoningEffort() throws Exception {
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
    }

    @Test
    void customComplexityThresholdHigherThanScoreRoutesToLocal() throws Exception {
        when(complexityRouterService.scoreComplexity(any())).thenReturn(0.60);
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
                List.of(new ChatCompletionRequest.Message("user", "Moderate prompt")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "auto", null, false, 0.75))
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        JsonNode jsonBody = objectMapper.readTree(capturedLocalBody.get());
        assertThat(jsonBody.get("model").asText()).isEqualTo("qwen2.5:1.5b");
        assertThat(meterRegistry.find("llm.gateway.routing.decisions")
                .tag("reason", "complexity_simple")
                .counter()
                .count()).isEqualTo(1.0);
    }

    @Test
    void customComplexityThresholdLowerThanScoreRoutesToGemini() throws Exception {
        when(complexityRouterService.scoreComplexity(any())).thenReturn(0.35);
        AtomicReference<String> capturedBody = new AtomicReference<>();

        ExchangeFunction geminiExchange = request -> {
            capturedBody.set(extractBody(request));
            return Mono.just(ClientResponse.create(HttpStatus.OK)
                    .header(HttpHeaders.CONTENT_TYPE, MediaType.TEXT_EVENT_STREAM_VALUE)
                    .body("data: [DONE]\n\n")
                    .build());
        };

        LlmRoutingService service = buildService("test-gemini-key", geminiExchange);
        ChatCompletionRequest req = new ChatCompletionRequest(
                null,
                List.of(new ChatCompletionRequest.Message("user", "Simple-ish prompt")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "auto", null, false, 0.30))
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        JsonNode jsonBody = objectMapper.readTree(capturedBody.get());
        assertThat(jsonBody.get("model").asText()).isEqualTo("gemini-3.5-flash-lite");
        assertThat(meterRegistry.find("llm.gateway.routing.decisions")
                .tag("reason", "complexity_hard")
                .counter()
                .count()).isEqualTo(1.0);
    }

    @Test
    void nullCustomComplexityThresholdUsesConfiguredDefault() throws Exception {
        when(complexityRouterService.scoreComplexity(any())).thenReturn(0.45);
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
                List.of(new ChatCompletionRequest.Message("user", "Default threshold prompt")),
                true,
                null
        );

        StepVerifier.create(service.routeAndStream(req, "auto", null, false, null))
                .assertNext(sse -> assertThat(sse.data()).isEqualTo("[DONE]"))
                .verifyComplete();

        JsonNode jsonBody = objectMapper.readTree(capturedLocalBody.get());
        assertThat(jsonBody.get("model").asText()).isEqualTo("qwen2.5:1.5b");
        assertThat(meterRegistry.find("llm.gateway.routing.decisions")
                .tag("reason", "complexity_simple")
                .counter()
                .count()).isEqualTo(1.0);
    }

    private LlmRoutingService buildService(String apiKey, ExchangeFunction cloudExchange) {
        ExchangeFunction failLocal = req -> Mono.error(new AssertionError("Unexpected local call"));
        return buildService(apiKey, failLocal, cloudExchange);
    }

    private LlmRoutingService buildService(
            String apiKey, ExchangeFunction localExchange, ExchangeFunction cloudExchange) {
        GatewayProperties props = new GatewayProperties();
        props.getCloud().setProvider("gemini");

        GatewayProperties.CloudProviderConfig gemini = new GatewayProperties.CloudProviderConfig();
        gemini.setEnabled(true);
        gemini.setUrl("https://generativelanguage.googleapis.com/v1beta/openai");
        gemini.setApiKey(apiKey);
        gemini.setModel("gemini-3.5-flash-lite");
        gemini.setNodeLabel("cloud-gemini-flash-lite");
        gemini.setReasoningEffort("low");
        props.getCloud().getProviders().put("gemini", gemini);

        WebClient localClient = WebClient.builder()
                .baseUrl("http://localhost:11434/v1")
                .exchangeFunction(localExchange)
                .build();

        WebClient cloudClient = WebClient.builder()
                .baseUrl(gemini.getUrl())
                .defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer " + apiKey)
                .exchangeFunction(cloudExchange)
                .build();

        return new LlmRoutingService(
                localClient,
                cloudClient,
                semanticCacheService,
                meterRegistry,
                complexityRouterService,
                props
        );
    }

    private String extractBody(ClientRequest request) {
        MockClientHttpRequest mockRequest = new MockClientHttpRequest(request.method(), request.url());
        request.body().insert(mockRequest, new org.springframework.web.reactive.function.BodyInserter.Context() {
            @Override
            public List<org.springframework.http.codec.HttpMessageWriter<?>> messageWriters() {
                return org.springframework.web.reactive.function.client.ExchangeStrategies.withDefaults().messageWriters();
            }

            @Override
            public java.util.Optional<org.springframework.http.server.reactive.ServerHttpRequest> serverRequest() {
                return java.util.Optional.empty();
            }

            @Override
            public java.util.Map<String, Object> hints() {
                return java.util.Collections.emptyMap();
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
