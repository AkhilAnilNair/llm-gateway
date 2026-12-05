package com.ai.llm_gateway.config;

import org.junit.jupiter.api.Test;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.boot.test.context.ConfigDataApplicationContextInitializer;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Configuration;

import static org.assertj.core.api.Assertions.assertThat;

class WebClientConfigTest {

    private final ApplicationContextRunner contextRunner = new ApplicationContextRunner()
            .withInitializer(new ConfigDataApplicationContextInitializer())
            .withUserConfiguration(PropertiesEnablementConfig.class, WebClientConfig.class);

    @Test
    void loadsGeminiCloudClientAndExcludesGroqBeanByDefault() {
        contextRunner.run(context -> {
            assertThat(context).hasNotFailed();
            assertThat(context).hasBean("cloudClient");
            assertThat(context).hasBean("localMetalClient");
            assertThat(context).doesNotHaveBean("cloudGroqClient");

            GatewayProperties props = context.getBean(GatewayProperties.class);
            assertThat(props.getCloud().getProvider()).isEqualTo("gemini");
            assertThat(props.getCloud().isInsecureSsl()).isFalse();
            assertThat(props.getCloud().getProviders().get("groq").isEnabled()).isFalse();
            assertThat(props.getCloud().activeCloudProvider().getModel()).isEqualTo("gemini-3.5-flash-lite");
            assertThat(props.getCloud().activeCloudProvider().getNodeLabel()).isEqualTo("cloud-gemini-flash-lite");
            assertThat(props.getCloud().activeCloudProvider().getReasoningEffort()).isEqualTo("low");
        });
    }

    @Test
    void supportsGeminiApiKeyFromEnvironmentOrApplicationProperty() {
        contextRunner
                .withPropertyValues("GEMINI_API_KEY=env-gemini-secret")
                .run(context -> {
                    assertThat(context).hasNotFailed();
                    GatewayProperties props = context.getBean(GatewayProperties.class);
                    assertThat(props.getCloud().activeCloudProvider().getApiKey())
                            .isEqualTo("env-gemini-secret");
                });

        contextRunner
                .withPropertyValues("gateway.cloud.providers.gemini.api-key=prop-gemini-secret")
                .run(context -> {
                    assertThat(context).hasNotFailed();
                    GatewayProperties props = context.getBean(GatewayProperties.class);
                    assertThat(props.getCloud().activeCloudProvider().getApiKey())
                            .isEqualTo("prop-gemini-secret");
                });
    }

    @Test
    void failsStartupWhenSelectingDisabledGroqProvider() {
        contextRunner
                .withPropertyValues("gateway.cloud.provider=groq")
                .run(context -> {
                    assertThat(context).hasFailed();
                    assertThat(context.getStartupFailure())
                            .hasRootCauseInstanceOf(IllegalStateException.class)
                            .hasMessageContaining("groq")
                            .hasMessageContaining("disabled");
                });
    }

    @Configuration(proxyBeanMethods = false)
    @EnableConfigurationProperties(GatewayProperties.class)
    static class PropertiesEnablementConfig {
    }
}
