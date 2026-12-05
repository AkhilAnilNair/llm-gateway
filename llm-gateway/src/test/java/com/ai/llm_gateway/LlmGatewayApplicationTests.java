package com.ai.llm_gateway;

import com.ai.llm_gateway.service.EmbeddingService;
import com.ai.llm_gateway.service.SemanticCacheService;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;

@SpringBootTest
class LlmGatewayApplicationTests {

	@MockitoBean
	private EmbeddingService embeddingService;

	@MockitoBean
	private SemanticCacheService semanticCacheService;

	@Test
	void contextLoads() {
	}

}
