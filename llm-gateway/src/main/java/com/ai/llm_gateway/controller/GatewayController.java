package com.ai.llm_gateway.controller;

import com.ai.llm_gateway.dto.ChatCompletionRequest;
import com.ai.llm_gateway.service.LlmRoutingService;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import reactor.core.publisher.Flux;

@RestController
public class GatewayController {

    private final LlmRoutingService routingService;

    public GatewayController(LlmRoutingService routingService) {
        this.routingService = routingService;
    }

    @PostMapping(value = "/v1/chat/completions", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<ServerSentEvent<String>> completions(
            @RequestBody ChatCompletionRequest request,
            @RequestHeader(value = "X-Route-Tier", defaultValue = "auto") String tier,
            @RequestHeader(value = "X-Cache-Threshold", required = false) Double customCacheThreshold,
            @RequestHeader(value = "X-Cache-Write", defaultValue = "true") boolean allowCacheWrite,
            @RequestHeader(value = "X-Complexity-Threshold", required = false) Double customComplexityThreshold) {
        if (customComplexityThreshold != null && !Double.isFinite(customComplexityThreshold)) {
            throw new ResponseStatusException(
                    HttpStatus.BAD_REQUEST, "X-Complexity-Threshold must be a finite number");
        }
        return routingService.routeAndStream(
                request, tier, customCacheThreshold, allowCacheWrite, customComplexityThreshold);
    }

}
