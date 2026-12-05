package com.ai.llm_gateway.config;

import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.ConfigDataApplicationContextInitializer;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.support.PropertySourcesPlaceholderConfigurer;
import org.springframework.core.env.Environment;

import static org.assertj.core.api.Assertions.assertThat;

class WebClientConfigTest {

    private final ApplicationContextRunner contextRunner = new ApplicationContextRunner()
            .withInitializer(new ConfigDataApplicationContextInitializer())
            .withUserConfiguration(PlaceholderConfig.class, WebClientConfig.class);

    @Test
    void registersCloudClientAndGeminiDefaultsWithoutGroqBean() {
        contextRunner.run(context -> {
            assertThat(context).hasNotFailed();
            assertThat(context).hasBean("cloudClient");
            assertThat(context).hasBean("localMetalClient");
            assertThat(context).doesNotHaveBean("cloudGroqClient");

            Environment env = context.getEnvironment();
            assertThat(env.getProperty("gateway.nodes.cloud-url"))
                    .isEqualTo("https://generativelanguage.googleapis.com/v1beta/openai");
            assertThat(env.getProperty("gateway.nodes.cloud-model")).isEqualTo("gemini-3.5-flash-lite");
            assertThat(env.getProperty("gateway.nodes.cloud-node-label")).isEqualTo("cloud-gemini-flash-lite");
            assertThat(env.getProperty("gateway.nodes.cloud-reasoning-effort")).isEqualTo("low");
        });
    }

    @Test
    void supportsGeminiApiKeyFromEnvironmentOrApplicationProperty() {
        contextRunner
                .withPropertyValues("GEMINI_API_KEY=env-gemini-secret")
                .run(context -> {
                    assertThat(context).hasNotFailed();
                    assertThat(context.getEnvironment().getProperty("gateway.nodes.cloud-api-key"))
                            .isEqualTo("env-gemini-secret");
                });

        contextRunner
                .withPropertyValues("gateway.nodes.cloud-api-key=prop-gemini-secret")
                .run(context -> {
                    assertThat(context).hasNotFailed();
                    assertThat(context.getEnvironment().getProperty("gateway.nodes.cloud-api-key"))
                            .isEqualTo("prop-gemini-secret");
                });
    }

    @Configuration(proxyBeanMethods = false)
    static class PlaceholderConfig {
        @Bean
        static PropertySourcesPlaceholderConfigurer propertySourcesPlaceholderConfigurer() {
            return new PropertySourcesPlaceholderConfigurer();
        }
    }
}
