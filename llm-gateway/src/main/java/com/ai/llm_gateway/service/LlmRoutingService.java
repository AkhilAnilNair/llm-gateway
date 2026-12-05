package com.ai.llm_gateway.service;

import com.ai.llm_gateway.config.WebClientConfig;
import com.ai.llm_gateway.dto.ChatCompletionRequest;
import io.micrometer.core.instrument.MeterRegistry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatusCode;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.time.Duration;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

@Service
public class LlmRoutingService {
    private static final Logger log = LoggerFactory.getLogger(LlmRoutingService.class);

    private final WebClient localMetalClient;
    private final WebClient cloudClient;
    private final MeterRegistry meterRegistry;
    private final String localModel;
    private final String localNodeLabel;
    private final String cloudModel;
    private final String cloudNodeLabel;
    private final String cloudReasoningEffort;
    private final boolean cloudApiKeyConfigured;

    public LlmRoutingService(
            @Qualifier("localMetalClient") WebClient localMetalClient,
            @Qualifier("cloudClient") WebClient cloudClient,
            MeterRegistry meterRegistry,
            @Value("${gateway.nodes.local-model:qwen2.5:1.5b}") String localModel,
            @Value("${gateway.nodes.local-node-label:local-m2-1.5b}") String localNodeLabel,
            @Value("${gateway.nodes.cloud-model:gemini-3.5-flash-lite}") String cloudModel,
            @Value("${gateway.nodes.cloud-node-label:cloud-gemini-flash-lite}") String cloudNodeLabel,
            @Value("${gateway.nodes.cloud-reasoning-effort:low}") String cloudReasoningEffort,
            @Value("${gateway.nodes.cloud-api-key:}") String cloudApiKey) {
        this.localMetalClient = localMetalClient;
        this.cloudClient = cloudClient;
        this.meterRegistry = meterRegistry;
        this.localModel = localModel;
        this.localNodeLabel = localNodeLabel;
        this.cloudModel = cloudModel;
        this.cloudNodeLabel = cloudNodeLabel;
        this.cloudReasoningEffort = cloudReasoningEffort;
        this.cloudApiKeyConfigured = WebClientConfig.isApiKeyConfigured(cloudApiKey);
    }

    public Flux<ServerSentEvent<String>> routeAndStream(ChatCompletionRequest request, String tier) {
        boolean isStrongTier = "strong".equalsIgnoreCase(tier);
        if (isStrongTier && !cloudApiKeyConfigured) {
            return Flux.error(new IllegalStateException(
                    "Cloud API key is missing or still set to placeholder. Set GEMINI_API_KEY or gateway.nodes.cloud-api-key."));
        }

        long requestStartNs = System.nanoTime();
        AtomicLong firstTokenTimeNs = new AtomicLong(0);
        AtomicBoolean firstTokenSeen = new AtomicBoolean(false);
        AtomicInteger tokenChunks = new AtomicInteger(0);

        WebClient client = isStrongTier ? cloudClient : localMetalClient;
        String targetModel = isStrongTier ? cloudModel : localModel;
        String nodeLabel = isStrongTier ? cloudNodeLabel : localNodeLabel;
        String targetReasoningEffort = isStrongTier ? cloudReasoningEffort : null;

        return client.post()
                .uri("/chat/completions")
                .contentType(MediaType.APPLICATION_JSON)
                .accept(MediaType.TEXT_EVENT_STREAM)
                .bodyValue(request.withTarget(targetModel, targetReasoningEffort))
                .retrieve()
                .onStatus(HttpStatusCode::isError, response ->
                        response.bodyToMono(String.class)
                                .defaultIfEmpty("")
                                .flatMap(body -> {
                                    String detail = "Downstream LLM (" + nodeLabel + ") returned HTTP "
                                            + response.statusCode().value()
                                            + (body.isBlank() ? "" : ": " + body);
                                    log.error(detail);
                                    return Mono.error(new IllegalStateException(detail));
                                }))
                .bodyToFlux(String.class)
                .filter(chunk -> !chunk.isBlank())
                .doOnNext(chunk -> {
                    if (firstTokenSeen.compareAndSet(false, true)) {
                        long now = System.nanoTime();
                        firstTokenTimeNs.set(now);
                        meterRegistry.timer("llm.gateway.ttft", "node", nodeLabel)
                                .record(Duration.ofNanos(now - requestStartNs));
                    }
                    if (!"[DONE]".equals(chunk.trim())) {
                        tokenChunks.incrementAndGet();
                    }
                })
                .map(chunk -> ServerSentEvent.<String>builder().data(chunk).build())
                .doOnComplete(() -> {
                    long endTimeNs = System.nanoTime();
                    long totalNs = endTimeNs - requestStartNs;
                    meterRegistry.timer("llm.gateway.e2e.latency", "node", nodeLabel)
                            .record(Duration.ofNanos(totalNs));

                    int chunks = tokenChunks.get();
                    if (chunks > 1 && firstTokenTimeNs.get() > 0) {
                        long decodeDurationNs = endTimeNs - firstTokenTimeNs.get();
                        long tpotNs = decodeDurationNs / (chunks - 1);
                        meterRegistry.timer("llm.gateway.tpot", "node", nodeLabel)
                                .record(Duration.ofNanos(tpotNs));
                    }
                    meterRegistry.counter("llm.gateway.tokens.total", "node", nodeLabel)
                            .increment(chunks);
                });
    }
}
