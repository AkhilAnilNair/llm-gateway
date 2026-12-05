package com.ai.llm_gateway.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Configuration properties for gateway nodes, cloud provider selection, and routing thresholds.
 */
@ConfigurationProperties(prefix = "gateway")
public class GatewayProperties {

    private Cloud cloud = new Cloud();
    private Nodes nodes = new Nodes();
    private Router router = new Router();

    /**
     * Returns true when an API key is missing or still holds the sample placeholder prefix.
     */
    public static boolean isPlaceholderOrBlank(String value) {
        return value == null || value.isBlank() || value.startsWith("AIza_your_");
    }

    public Cloud getCloud() {
        return cloud;
    }

    public void setCloud(Cloud cloud) {
        this.cloud = cloud;
    }

    public Nodes getNodes() {
        return nodes;
    }

    public void setNodes(Nodes nodes) {
        this.nodes = nodes;
    }

    public Router getRouter() {
        return router;
    }

    public void setRouter(Router router) {
        this.router = router;
    }

    /**
     * Cloud provider toggle and registry settings.
     */
    public static class Cloud {
        private String provider = "gemini";
        private boolean insecureSsl = false;
        private Map<String, CloudProviderConfig> providers = new LinkedHashMap<>();

        /**
         * Resolves and validates the active cloud provider configuration, rejecting disabled providers.
         */
        public CloudProviderConfig activeCloudProvider() {
            if (provider == null || provider.isBlank()) {
                throw new IllegalStateException("gateway.cloud.provider must not be blank");
            }
            CloudProviderConfig config = providers.get(provider);
            if (config == null) {
                throw new IllegalStateException("Unknown cloud provider '" + provider
                        + "'. Configured providers: " + providers.keySet());
            }
            if (!config.isEnabled()) {
                throw new IllegalStateException("Cloud provider '" + provider
                        + "' is disabled (gateway.cloud.providers." + provider + ".enabled=false)");
            }
            if (config.getUrl() == null || config.getUrl().isBlank()) {
                throw new IllegalStateException("Missing URL for cloud provider '" + provider + "'");
            }
            if (config.getModel() == null || config.getModel().isBlank()) {
                throw new IllegalStateException("Missing model for cloud provider '" + provider + "'");
            }
            return config;
        }

        public String getProvider() {
            return provider;
        }

        public void setProvider(String provider) {
            this.provider = provider;
        }

        public boolean isInsecureSsl() {
            return insecureSsl;
        }

        public void setInsecureSsl(boolean insecureSsl) {
            this.insecureSsl = insecureSsl;
        }

        public Map<String, CloudProviderConfig> getProviders() {
            return providers;
        }

        public void setProviders(Map<String, CloudProviderConfig> providers) {
            this.providers = providers;
        }
    }

    /**
     * Connection and model settings for an OpenAI-compatible cloud provider.
     */
    public static class CloudProviderConfig {
        private boolean enabled;
        private String url;
        private String apiKey;
        private String model;
        private String nodeLabel;
        private String reasoningEffort;

        /**
         * Returns the configured metric label or falls back to the provider key so metric tags stay non-blank.
         */
        public String resolveNodeLabel(String fallback) {
            return (nodeLabel != null && !nodeLabel.isBlank()) ? nodeLabel.trim() : fallback;
        }

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public String getUrl() {
            return url;
        }

        public void setUrl(String url) {
            this.url = url;
        }

        public String getApiKey() {
            return apiKey;
        }

        public void setApiKey(String apiKey) {
            this.apiKey = apiKey;
        }

        public String getModel() {
            return model;
        }

        public void setModel(String model) {
            this.model = model;
        }

        public String getNodeLabel() {
            return nodeLabel;
        }

        public void setNodeLabel(String nodeLabel) {
            this.nodeLabel = nodeLabel;
        }

        public String getReasoningEffort() {
            return reasoningEffort;
        }

        public void setReasoningEffort(String reasoningEffort) {
            this.reasoningEffort = reasoningEffort;
        }
    }

    /**
     * Local inference node configuration.
     */
    public static class Nodes {
        private String localUrl = "http://localhost:11434/v1";
        private String localModel = "qwen2.5:1.5b";
        private String localNodeLabel = "local-m2-1.5b";

        public String getLocalUrl() {
            return localUrl;
        }

        public void setLocalUrl(String localUrl) {
            this.localUrl = localUrl;
        }

        public String getLocalModel() {
            return localModel;
        }

        public void setLocalModel(String localModel) {
            this.localModel = localModel;
        }

        public String getLocalNodeLabel() {
            return localNodeLabel;
        }

        public void setLocalNodeLabel(String localNodeLabel) {
            this.localNodeLabel = localNodeLabel;
        }
    }

    /**
     * Complexity and local concurrency threshold settings.
     */
    public static class Router {
        private double complexityThreshold = 0.50;
        private int maxLocalParallel = 2;

        public double getComplexityThreshold() {
            return complexityThreshold;
        }

        public void setComplexityThreshold(double complexityThreshold) {
            this.complexityThreshold = complexityThreshold;
        }

        public int getMaxLocalParallel() {
            return maxLocalParallel;
        }

        public void setMaxLocalParallel(int maxLocalParallel) {
            this.maxLocalParallel = maxLocalParallel;
        }
    }
}
