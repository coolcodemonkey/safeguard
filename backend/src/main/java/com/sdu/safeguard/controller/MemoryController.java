package com.sdu.safeguard.controller;

import com.sdu.safeguard.dto.MemoryItem;
import com.sdu.safeguard.dto.Result;
import com.sdu.safeguard.memory.MemoryService;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

/**
 * 记忆检索 REST API。
 * 供 Python LangGraph Agent Service 调用，
 * 获取会话的历史记忆以增强推理上下文。
 */
@Slf4j
@RestController
@RequestMapping("/api")
@RequiredArgsConstructor
public class MemoryController {

    private final MemoryService memoryService;

    /**
     * 检索会话相关的混合记忆。
     * Python Agent 在 Planning / Executor 阶段调用此接口，
     * 获取 STM（短期）+ LTM（长期）混合记忆作为推理上下文。
     */
    @PostMapping("/memory/retrieve")
    public Result<List<MemoryItem>> retrieveMemory(@RequestBody Map<String, String> request) {
        String sessionId = request.get("sessionId");
        String query = request.get("query");

        if (sessionId == null || sessionId.isBlank()) {
            return Result.error("sessionId 不能为空");
        }

        try {
            List<MemoryItem> memories = memoryService.retrieveRelevantMemory(
                    sessionId,
                    query != null ? query : ""
            );
            return Result.success(memories);
        } catch (Exception e) {
            log.error("记忆检索失败: sessionId={}", sessionId, e);
            return Result.error("记忆检索失败: " + e.getMessage());
        }
    }

    /**
     * 存储一条记忆。
     * Python Agent 在分析完成后调用，将重要发现持久化为长期记忆。
     */
    @PostMapping("/memory/store")
    public Result<String> storeMemory(@RequestBody Map<String, Object> request) {
        String sessionId = (String) request.get("sessionId");
        String role = (String) request.getOrDefault("role", "assistant");
        String content = (String) request.get("content");
        @SuppressWarnings("unchecked")
        List<String> tags = (List<String>) request.getOrDefault("tags", List.of());

        if (sessionId == null || sessionId.isBlank() || content == null || content.isBlank()) {
            return Result.error("sessionId 和 content 不能为空");
        }

        try {
            memoryService.addShortTerm(sessionId, role, content, tags);
            return Result.success("记忆已存储");
        } catch (Exception e) {
            log.error("记忆存储失败: sessionId={}", sessionId, e);
            return Result.error("记忆存储失败: " + e.getMessage());
        }
    }
}
