package com.ai.llm_gateway.config;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class GatewayPropertiesTest {

    @Test
    void activeCloudProviderReturnsGeminiWhenEnabled() {
        GatewayProperties properties = createDefaultProperties();

        GatewayProperties.CloudProviderConfig active = properties.getCloud().activeCloudProvider();

        assertThat(active.getModel()).isEqualTo("gemini-3.5-flash-lite");
        assertThat(active.getNodeLabel()).isEqualTo("cloud-gemini-flash-lite");
        assertThat(active.getReasoningEffort()).isEqualTo("low");
        assertThat(active.getUrl()).isEqualTo("https://generativelanguage.googleapis.com/v1beta/openai");
    }

    @Test
    void activeCloudProviderRejectsDisabledGroq() {
        GatewayProperties properties = createDefaultProperties();
        properties.getCloud().setProvider("groq");

        assertThatThrownBy(() -> properties.getCloud().activeCloudProvider())
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("disabled")
                .hasMessageContaining("groq");
    }

    @Test
    void activeCloudProviderRejectsUnknownProvider() {
        GatewayProperties properties = createDefaultProperties();
        properties.getCloud().setProvider("nonexistent");

        assertThatThrownBy(() -> properties.getCloud().activeCloudProvider())
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("Unknown cloud provider");
    }

    @Test
    void isPlaceholderOrBlankDetectsMissingAndSampleKeys() {
        assertThat(GatewayProperties.isPlaceholderOrBlank(null)).isTrue();
        assertThat(GatewayProperties.isPlaceholderOrBlank("   ")).isTrue();
        assertThat(GatewayProperties.isPlaceholderOrBlank("AIza_your_gemini_key_here")).isTrue();
        assertThat(GatewayProperties.isPlaceholderOrBlank("AIzaSyRealKeyExample123")).isFalse();
    }

    private GatewayProperties createDefaultProperties() {
        GatewayProperties properties = new GatewayProperties();
        properties.getCloud().setProvider("gemini");

        GatewayProperties.CloudProviderConfig gemini = new GatewayProperties.CloudProviderConfig();
        gemini.setEnabled(true);
        gemini.setUrl("https://generativelanguage.googleapis.com/v1beta/openai");
        gemini.setApiKey("test-gemini-key");
        gemini.setModel("gemini-3.5-flash-lite");
        gemini.setNodeLabel("cloud-gemini-flash-lite");
        gemini.setReasoningEffort("low");

        GatewayProperties.CloudProviderConfig groq = new GatewayProperties.CloudProviderConfig();
        groq.setEnabled(false);
        groq.setUrl("https://api.groq.com/openai/v1");
        groq.setModel("openai/gpt-oss-20b");
        groq.setNodeLabel("cloud-groq-70b");

        properties.getCloud().getProviders().put("gemini", gemini);
        properties.getCloud().getProviders().put("groq", groq);
        return properties;
    }
}
