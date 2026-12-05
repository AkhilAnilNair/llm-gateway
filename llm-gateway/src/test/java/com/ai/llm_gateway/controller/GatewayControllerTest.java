package com.ai.llm_gateway.controller;

import com.ai.llm_gateway.dto.ChatCompletionRequest;
import com.ai.llm_gateway.service.LlmRoutingService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.test.web.reactive.server.WebTestClient;
import reactor.core.publisher.Flux;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class GatewayControllerTest {

    private LlmRoutingService routingService;
    private WebTestClient webTestClient;

    @BeforeEach
    void setUp() {
        routingService = mock(LlmRoutingService.class);
        webTestClient = WebTestClient.bindToController(new GatewayController(routingService)).build();

        when(routingService.routeAndStream(any(), any(), any(), anyBoolean(), any()))
                .thenReturn(Flux.just(ServerSentEvent.<String>builder().data("[DONE]").build()));
    }

    @Test
    void completionsDefaultsRouteTierToAutoAndCacheWriteToTrue() {
        webTestClient.post()
                .uri("/v1/chat/completions")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue("{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}")
                .exchange()
                .expectStatus().isOk();

        verify(routingService).routeAndStream(
                any(ChatCompletionRequest.class),
                eq("auto"),
                isNull(),
                eq(true),
                isNull()
        );
    }

    @Test
    void completionsForwardsCustomRoutingAndThresholdHeaders() {
        webTestClient.post()
                .uri("/v1/chat/completions")
                .header("X-Route-Tier", "strong")
                .header("X-Cache-Threshold", "0.85")
                .header("X-Cache-Write", "false")
                .header("X-Complexity-Threshold", "0.70")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue("{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}")
                .exchange()
                .expectStatus().isOk();

        verify(routingService).routeAndStream(
                any(ChatCompletionRequest.class),
                eq("strong"),
                eq(0.85),
                eq(false),
                eq(0.70)
        );
    }

    @Test
    void completionsRejectsNonFiniteComplexityThreshold() {
        webTestClient.post()
                .uri("/v1/chat/completions")
                .header("X-Complexity-Threshold", "NaN")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue("{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}")
                .exchange()
                .expectStatus().isBadRequest();

        verify(routingService, never()).routeAndStream(any(), any(), any(), anyBoolean(), any());
    }
}
