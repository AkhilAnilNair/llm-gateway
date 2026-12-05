package com.ai.llm_gateway.service;

import com.ai.llm_gateway.config.GatewayProperties;
import com.ai.llm_gateway.dto.ChatCompletionRequest;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.micrometer.core.instrument.MeterRegistry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.http.HttpStatusCode;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

@Service
public class LlmRoutingService {
    private static final Logger log = LoggerFactory.getLogger(LlmRoutingService.class);

    private final WebClient localMetalClient;
    private final WebClient cloudClient;
    private final SemanticCacheService semanticCacheService;
    private final MeterRegistry meterRegistry;
    private final ObjectMapper objectMapper = new ObjectMapper();
    private final ComplexityRouterService complexityRouterService;
    private final AtomicInteger inflightLocalRequests;
    private final int maxLocalParallel;
    private final double complexityThreshold;
    private final String localModel;
    private final String localNodeLabel;
    private final String cloudProviderName;
    private final String cloudModel;
    private final String cloudNodeLabel;
    private final String cloudReasoningEffort;
    private final boolean cloudApiKeyConfigured;

    public LlmRoutingService(
            @Qualifier("localMetalClient") WebClient localMetalClient,
            @Qualifier("cloudClient") WebClient cloudClient,
            SemanticCacheService semanticCacheService,
            MeterRegistry meterRegistry,
            ComplexityRouterService complexityRouterService,
            GatewayProperties properties) {
        this.localMetalClient = localMetalClient;
        this.cloudClient = cloudClient;
        this.semanticCacheService = semanticCacheService;
        this.meterRegistry = meterRegistry;
        this.complexityRouterService = complexityRouterService;
        this.inflightLocalRequests = new AtomicInteger(0);
        this.maxLocalParallel = properties.getRouter().getMaxLocalParallel();
        this.complexityThreshold = properties.getRouter().getComplexityThreshold();
        this.localModel = properties.getNodes().getLocalModel();
        this.localNodeLabel = properties.getNodes().getLocalNodeLabel();

        GatewayProperties.CloudProviderConfig activeCloud = properties.getCloud().activeCloudProvider();
        this.cloudProviderName = properties.getCloud().getProvider();
        this.cloudModel = activeCloud.getModel();
        this.cloudNodeLabel = activeCloud.resolveNodeLabel(this.cloudProviderName);
        this.cloudReasoningEffort = activeCloud.getReasoningEffort();
        this.cloudApiKeyConfigured = !GatewayProperties.isPlaceholderOrBlank(activeCloud.getApiKey());

        meterRegistry.gauge("llm.gateway.local.inflight", inflightLocalRequests);
    }

    public Flux<ServerSentEvent<String>> routeAndStream(
            ChatCompletionRequest request, String tier, Double customThreshold, boolean allowCacheWrite) {
        return routeAndStream(request, tier, customThreshold, allowCacheWrite, null);
    }

    public Flux<ServerSentEvent<String>> routeAndStream(
            ChatCompletionRequest request,
            String tier,
            Double customCacheThreshold,
            boolean allowCacheWrite,
            Double customComplexityThreshold) {
        long requestStartNs = System.nanoTime();
        String userPrompt = extractLatestUserPrompt(request);

        return Mono.fromCallable(() -> semanticCacheService.lookup(userPrompt, customCacheThreshold))
                .subscribeOn(Schedulers.boundedElastic())
                .flatMapMany(cacheResult -> {
                    // 1. TIER-1 SEMANTIC CACHE HIT: Short-circuit the LLM completely!
                    if (cacheResult.hit()) {
                        long hitLatencyNs = System.nanoTime() - requestStartNs;
                        meterRegistry.timer("llm.gateway.ttft", "node", "redis-semantic-cache")
                                .record(Duration.ofNanos(hitLatencyNs));
                        meterRegistry.timer("llm.gateway.e2e.latency", "node", "redis-semantic-cache")
                                .record(Duration.ofNanos(hitLatencyNs));

                        String sseJson = formatAsOpenAiChunk(cacheResult.response(), cacheResult.similarity());
                        return Flux.just(
                                ServerSentEvent.<String>builder().data(sseJson).build(),
                                ServerSentEvent.<String>builder().data("[DONE]").build()
                        );
                    }

                    // 2. CACHE MISS: Run Tier-2 Complexity Router & Tier-3 Queue Overflow
                    return decideAndRoute(
                            request, tier, requestStartNs, userPrompt,
                            cacheResult.embedding(), allowCacheWrite, customComplexityThreshold);
                });
    }

    private Flux<ServerSentEvent<String>> decideAndRoute(
            ChatCompletionRequest request,
            String requestedTier,
            long requestStartNs,
            String userPrompt,
            float[] promptEmbedding,
            boolean allowCacheWrite,
            Double customComplexityThreshold) {

        boolean useStrongNode;
        String routingReason;

        if ("strong".equalsIgnoreCase(requestedTier)) {
            useStrongNode = true;
            routingReason = "manual_strong";
        } else if ("weak".equalsIgnoreCase(requestedTier)) {
            useStrongNode = false;
            routingReason = "manual_weak";
        } else {
            // AUTO MODE: Tier-2 Complexity Scoring (< 1 ms)
            double complexity = complexityRouterService.scoreComplexity(promptEmbedding);
            meterRegistry.summary("llm.gateway.complexity.score").record(complexity);
            double effectiveComplexityThreshold = (customComplexityThreshold != null)
                    ? customComplexityThreshold : complexityThreshold;

            if (complexity >= effectiveComplexityThreshold) {
                useStrongNode = true;
                routingReason = "complexity_hard";
            } else {
                useStrongNode = false;
                routingReason = "complexity_simple";
            }
        }

        // TIER-3: Queue-Aware Speculative Overflow
        boolean acquiredLocalSlot = false;
        if (!useStrongNode) {
            int current = inflightLocalRequests.getAndUpdate(v -> v < maxLocalParallel ? v + 1 : v);
            if (current < maxLocalParallel) {
                acquiredLocalSlot = true;
            } else {
                // Local GPU is saturated (2/2 slots full) -> Overflow to Cloud!
                useStrongNode = true;
                routingReason = "queue_overflow";
            }
        }

        meterRegistry.counter("llm.gateway.routing.decisions", "reason", routingReason).increment();

        final boolean releaseSlotOnFinish = acquiredLocalSlot;
        Flux<ServerSentEvent<String>> primaryStream = streamFromDownstreamLlm(
                request, useStrongNode, requestStartNs, userPrompt, promptEmbedding, allowCacheWrite);

        if (releaseSlotOnFinish) {
            return primaryStream
                    .doFinally(signal -> inflightLocalRequests.decrementAndGet())
                    .onErrorResume(err -> {
                        log.warn("Local LLM ({}) failed, falling back to cloud provider '{}': {}",
                                localNodeLabel, cloudProviderName, err.getMessage());
                        meterRegistry.counter("llm.gateway.routing.decisions", "reason", "error_fallback").increment();
                        return streamFromDownstreamLlm(
                                request, true, requestStartNs, userPrompt, promptEmbedding, allowCacheWrite);
                    });
        }
        return primaryStream;
    }

    private Flux<ServerSentEvent<String>> streamFromDownstreamLlm(
            ChatCompletionRequest request,
            boolean isStrongTier,
            long requestStartNs,
            String userPrompt,
            float[] promptEmbedding,
            boolean allowCacheWrite) {

        if (isStrongTier && !cloudApiKeyConfigured) {
            return Flux.error(new IllegalStateException(
                    "Cloud API key for provider '" + cloudProviderName
                            + "' is missing or still set to placeholder. Set GEMINI_API_KEY or gateway.cloud.providers."
                            + cloudProviderName + ".api-key."));
        }

        AtomicLong firstTokenTimeNs = new AtomicLong(0);
        AtomicBoolean firstTokenSeen = new AtomicBoolean(false);
        AtomicInteger tokenChunks = new AtomicInteger(0);
        StringBuilder fullResponseBuffer = new StringBuilder();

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
                        extractDeltaContent(chunk, fullResponseBuffer);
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

                    // Save assembled response + vector to Redis in background thread
                    String assembledText = fullResponseBuffer.toString();
                    if (allowCacheWrite && !assembledText.isBlank()) {
                        Mono.fromRunnable(() -> semanticCacheService.store(userPrompt, promptEmbedding, assembledText))
                                .subscribeOn(Schedulers.boundedElastic())
                                .subscribe(
                                        null,
                                        err -> System.err.println("REDIS STORE FAILED: " + err.getMessage())
                                );
                    }
                });
    }

    private String extractLatestUserPrompt(ChatCompletionRequest request) {
        if (request.messages() == null || request.messages().isEmpty()) return "";
        return request.messages().get(request.messages().size() - 1).content();
    }

    private void extractDeltaContent(String rawJsonChunk, StringBuilder buffer) {
        try {
            String cleanJson = rawJsonChunk.startsWith("data:")
                    ? rawJsonChunk.substring(5).trim() : rawJsonChunk.trim();
            if ("[DONE]".equals(cleanJson)) return;
            JsonNode root = objectMapper.readTree(cleanJson);
            JsonNode contentNode = root.path("choices").path(0).path("delta").path("content");
            if (!contentNode.isMissingNode() && !contentNode.isNull()) {
                buffer.append(contentNode.asText());
            }
        } catch (Exception ignored) {}
    }

    private String formatAsOpenAiChunk(String cachedContent, double similarity) {
        try {
            Map<String, Object> payload = Map.of(
                    "id", "chatcmpl-cache-hit",
                    "object", "chat.completion.chunk",
                    "model", "redis-semantic-cache",
                    "similarity", similarity,
                    "choices", List.of(Map.of(
                            "index", 0,
                            "delta", Map.of("content", cachedContent),
                            "finish_reason", "stop"
                    ))
            );
            return objectMapper.writeValueAsString(payload);
        } catch (Exception e) {
            return "{\"choices\":[{\"delta\":{\"content\":\"Cached response\"}}]}";
        }
    }
}