package com.ai.llm_gateway.config;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.HttpHeaders;
import org.springframework.web.reactive.function.client.WebClient;

/**
 * Configures reactive WebClient beans for the local Ollama node and cloud Gemini endpoint.
 */
@Configuration
public class WebClientConfig {

    private static final Logger log = LoggerFactory.getLogger(WebClientConfig.class);

    /**
     * Returns true when an API key is non-blank and does not hold a sample placeholder value.
     */
    public static boolean isApiKeyConfigured(String value) {
        return value != null && !value.isBlank() && !value.trim().startsWith("AIza_your_");
    }

    @Bean
    public WebClient.Builder webClientBuilder() {
        return WebClient.builder();
    }

    @Bean
    public WebClient localMetalClient(WebClient.Builder builder,
                                      @Value("${gateway.nodes.local-url}") String localUrl) {
        return builder.clone().baseUrl(localUrl.trim()).build();
    }

    @Bean
    public WebClient cloudClient(WebClient.Builder builder,
                                 @Value("${gateway.nodes.cloud-url}") String cloudUrl,
                                 @Value("${gateway.nodes.cloud-api-key:}") String apiKey) {
        WebClient.Builder clientBuilder = builder.clone().baseUrl(cloudUrl.trim());
        if (isApiKeyConfigured(apiKey)) {
            clientBuilder.defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer " + apiKey.trim());
        } else {
            log.warn("Cloud API key is missing or placeholder; set GEMINI_API_KEY to enable strong-tier routing.");
        }
        return clientBuilder.build();
    }
}
