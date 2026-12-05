package com.ai.llm_gateway.config;

import io.netty.handler.ssl.SslContext;
import io.netty.handler.ssl.SslContextBuilder;
import io.netty.handler.ssl.util.InsecureTrustManagerFactory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.netty.http.client.HttpClient;

import javax.net.ssl.SSLException;

/**
 * Configures reactive WebClient beans for the local inference node and active cloud LLM provider.
 */
@Configuration
public class WebClientConfig {

    private static final Logger log = LoggerFactory.getLogger(WebClientConfig.class);

    @Bean
    public WebClient.Builder webClientBuilder() {
        return WebClient.builder();
    }

    @Bean
    public WebClient localMetalClient(WebClient.Builder builder, GatewayProperties properties) {
        return builder.clone()
                .baseUrl(properties.getNodes().getLocalUrl().trim())
                .build();
    }

    @Bean
    public WebClient cloudClient(WebClient.Builder builder, GatewayProperties properties) throws SSLException {
        GatewayProperties.CloudProviderConfig activeProvider = properties.getCloud().activeCloudProvider();
        WebClient.Builder clientBuilder = builder.clone()
                .baseUrl(activeProvider.getUrl().trim());

        if (properties.getCloud().isInsecureSsl()) {
            log.warn("TLS certificate verification is disabled for cloud provider '{}' (gateway.cloud.insecure-ssl=true).",
                    properties.getCloud().getProvider());
            SslContext sslContext = SslContextBuilder.forClient()
                    .trustManager(InsecureTrustManagerFactory.INSTANCE)
                    .build();
            HttpClient httpClient = HttpClient.create()
                    .secure(sslSpec -> sslSpec.sslContext(sslContext));
            clientBuilder.clientConnector(new ReactorClientHttpConnector(httpClient));
        }

        String apiKey = activeProvider.getApiKey();
        if (GatewayProperties.isPlaceholderOrBlank(apiKey)) {
            log.warn("Cloud provider '{}' is active, but its API key is missing or still set to placeholder.",
                    properties.getCloud().getProvider());
        } else {
            clientBuilder.defaultHeader("Authorization", "Bearer " + apiKey.trim());
        }

        return clientBuilder.build();
    }
}
