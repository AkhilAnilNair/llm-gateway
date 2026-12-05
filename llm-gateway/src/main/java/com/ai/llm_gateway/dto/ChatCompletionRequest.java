package com.ai.llm_gateway.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.List;

@JsonInclude(JsonInclude.Include.NON_NULL)
public record ChatCompletionRequest(
        String model,
        List<Message> messages,
        Boolean stream,
        Double temperature,
        @JsonProperty("reasoning_effort") String reasoningEffort
) {

    public ChatCompletionRequest(String model, List<Message> messages, Boolean stream, Double temperature) {
        this(model, messages, stream, temperature, null);
    }

    public record Message(String role, String content) {}

    public ChatCompletionRequest withModel(String targetModel) {
        return withTarget(targetModel, null);
    }

    /**
     * Returns a streaming request copy targeting the given model and optional reasoning effort.
     */
    public ChatCompletionRequest withTarget(String targetModel, String targetReasoningEffort) {
        String normalizedEffort = (targetReasoningEffort != null && !targetReasoningEffort.isBlank())
                ? targetReasoningEffort.trim()
                : null;
        return new ChatCompletionRequest(
                targetModel,
                this.messages,
                true,
                this.temperature != null ? this.temperature : 0.2,
                normalizedEffort
        );
    }
}
