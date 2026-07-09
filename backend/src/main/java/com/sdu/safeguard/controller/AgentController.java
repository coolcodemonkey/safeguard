package com.sdu.safeguard.controller;

import com.sdu.safeguard.agent.AgentOrchestrator;
import com.sdu.safeguard.dto.OrchestratorRequest;
import com.sdu.safeguard.dto.OrchestratorResponse;
import com.sdu.safeguard.dto.Result;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;
import tools.jackson.databind.ObjectMapper;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Agent 控制器 - v2.0 双模式入口。
 *
 * 默认：转发请求到 Python LangGraph Agent Service（端口 8000），获得：
 *   - 原生 Function Calling（LLM 自主选择工具）
 *   - Plan-Execute-Reflect 推理闭环
 *   - SSE 流式推理过程推送
 *
 * 降级：Python 服务不可用时自动回退到旧版 Java AgentOrchestrator。
 */
@Slf4j
@RestController
@RequestMapping("/api/agent")
@RequiredArgsConstructor
public class AgentController {

    private static final String TEMP_DIR = System.getProperty("java.io.tmpdir") + "/safe_guard/";

    /**
     * Python LangGraph Agent Service 地址。
     * 可通过 AGENT_SERVICE_URL 环境变量覆盖，默认 localhost:8000。
     */
    @Value("${agent-service.url:http://localhost:8000}")
    private String agentServiceUrl;

    private final AgentOrchestrator orchestrator;
    private final RestTemplate restTemplate;

    // ================================================================
    //  公开端点
    // ================================================================

    /**
     * 通用多模态分析端点。
     * 支持 ANALYSIS / SIMULATION / MULTI_MODAL 三种模式。
     */
    @PostMapping("/analyze")
    public ResponseEntity<?> analyze(@RequestBody OrchestratorRequest request) {
        if (request == null || request.getQuery() == null || request.getQuery().isBlank()) {
            return ResponseEntity.badRequest().body(Result.error("查询内容不能为空"));
        }

        // 优先转发到 Python LangGraph Agent Service
        if (isAgentServiceAvailable()) {
            return forwardJsonStream("/api/agent/analyze", buildForwardBody(request));
        }

        // 降级：使用旧版 Java Orchestrator
        try {
            OrchestratorResponse response = orchestrator.execute(request);
            return ResponseEntity.ok(Result.success(response));
        } catch (Exception e) {
            log.error("Agent 分析异常", e);
            return ResponseEntity.internalServerError()
                    .body(Result.error("分析失败：" + e.getMessage()));
        }
    }

    /** 纯文本分析端点。 */
    @PostMapping("/analyze/text")
    public ResponseEntity<?> analyzeText(@RequestBody Map<String, Object> request) {
        String text = request != null ? (String) request.get("text") : null;
        if (text == null || text.isBlank()) {
            return ResponseEntity.badRequest().body(Result.error("文本不能为空"));
        }

        if (isAgentServiceAvailable()) {
            String sessionId = String.valueOf(request.getOrDefault("sessionId",
                    UUID.randomUUID().toString()));
            return forwardJsonStream("/api/agent/analyze/text",
                    Map.of("text", text, "session_id", sessionId));
        }

        // 降级：旧版逻辑
        String sessionId = String.valueOf(request.getOrDefault("sessionId",
                UUID.randomUUID().toString()));
        OrchestratorRequest agentRequest = OrchestratorRequest.builder()
                .query(text).sessionId(sessionId).mode("ANALYSIS")
                .requiredAgents(List.of("TEXT_ANALYSIS", "KNOWLEDGE"))
                .useReAct(true).useCoT(true).useRAG(true)
                .build();
        try {
            return ResponseEntity.ok(Result.success(orchestrator.execute(agentRequest)));
        } catch (Exception e) {
            return ResponseEntity.internalServerError()
                    .body(Result.error("分析失败：" + e.getMessage()));
        }
    }

    /** 诈骗场景模拟分析端点。 */
    @PostMapping("/simulate")
    public ResponseEntity<?> simulate(@RequestBody Map<String, Object> request) {
        String text = request != null ? (String) request.get("text") : null;
        if (text == null || text.isBlank()) {
            return ResponseEntity.badRequest().body(Result.error("输入不能为空"));
        }

        if (isAgentServiceAvailable()) {
            String sessionId = String.valueOf(request.getOrDefault("sessionId",
                    UUID.randomUUID().toString()));
            return forwardJsonStream("/api/agent/analyze",
                    Map.of("query", text, "mode", "SIMULATION", "session_id", sessionId));
        }

        // 降级：旧版逻辑
        String sessionId = String.valueOf(request.getOrDefault("sessionId",
                UUID.randomUUID().toString()));
        OrchestratorRequest agentRequest = OrchestratorRequest.builder()
                .query(text).sessionId(sessionId).mode("SIMULATION")
                .requiredAgents(List.of("SIMULATION", "KNOWLEDGE"))
                .useReAct(true).useCoT(false).useRAG(true)
                .build();
        try {
            return ResponseEntity.ok(Result.success(orchestrator.execute(agentRequest)));
        } catch (Exception e) {
            return ResponseEntity.internalServerError()
                    .body(Result.error("分析失败：" + e.getMessage()));
        }
    }

    /**
     * 多模态检测端点（音频/视频文件上传）。
     * 文件保存到临时目录后，将路径传给 Agent 服务进行分析。
     */
    @PostMapping("/detect")
    public ResponseEntity<?> detectMultiModal(
            @RequestParam("file") MultipartFile file,
            @RequestParam("type") String type,
            @RequestParam(value = "text", required = false) String text) {

        if (file.isEmpty()) {
            return ResponseEntity.badRequest().body(Result.badRequest("文件不能为空"));
        }
        if (!"audio".equalsIgnoreCase(type) && !"video".equalsIgnoreCase(type)) {
            return ResponseEntity.badRequest()
                    .body(Result.badRequest("type 必须为 audio 或 video"));
        }

        File destFile = null;
        try {
            // 保存上传文件到临时目录
            File tempDir = new File(TEMP_DIR);
            if (!tempDir.exists() && !tempDir.mkdirs()) {
                return ResponseEntity.internalServerError()
                        .body(Result.error("无法创建临时目录"));
            }
            String originalName = file.getOriginalFilename();
            String extension = "";
            if (originalName != null && originalName.contains(".")) {
                extension = originalName.substring(originalName.lastIndexOf('.'));
            }
            destFile = new File(tempDir, UUID.randomUUID() + extension);
            file.transferTo(destFile);
            String filePath = destFile.getAbsolutePath();
            log.info("多模态检测文件已保存: {} (type={})", filePath, type);

            String effectiveText = (text != null && !text.isBlank()) ? text
                    : "请检测此" + type + "文件";
            String sessionId = UUID.randomUUID().toString();

            if (isAgentServiceAvailable()) {
                // 传给 Python Agent：文件已在磁盘上，传路径即可
                return forwardJsonStream("/api/agent/analyze", Map.of(
                        "query", effectiveText,
                        "session_id", sessionId,
                        "mode", "MULTI_MODAL",
                        "file_path", filePath,
                        "file_type", type.toLowerCase()
                ));
            }

            // 降级：旧版 Orchestrator
            String agentType = "audio".equalsIgnoreCase(type)
                    ? "AUDIO_DETECTION" : "VIDEO_DETECTION";
            OrchestratorRequest agentRequest = OrchestratorRequest.builder()
                    .query(effectiveText).sessionId(sessionId).mode("MULTI_MODAL")
                    .requiredAgents(List.of(agentType, "KNOWLEDGE"))
                    .useReAct(true).useCoT(true).useRAG(true)
                    .filePath(filePath).fileType(type.toLowerCase())
                    .build();

            return ResponseEntity.ok(Result.success(orchestrator.execute(agentRequest)));

        } catch (IOException e) {
            log.error("文件处理失败", e);
            return ResponseEntity.internalServerError()
                    .body(Result.error("文件处理失败: " + e.getMessage()));
        } finally {
            // 清理临时文件，避免磁盘泄漏
            if (destFile != null && destFile.exists() && !destFile.delete()) {
                log.debug("多模态检测临时文件删除失败: {}", destFile.getAbsolutePath());
            }
        }
    }

    /**
     * 健康检查端点。
     * 返回当前活跃的引擎（Python LangGraph 或 Java Orchestrator）。
     */
    @GetMapping("/health")
    public Result<Map<String, Object>> health() {
        boolean pythonAvailable = isAgentServiceAvailable();
        return Result.success(Map.of(
                "java_orchestrator", "available",
                "python_langgraph", pythonAvailable ? "available" : "unavailable",
                "active", pythonAvailable ? "python_langgraph" : "java_orchestrator"
        ));
    }

    // ================================================================
    //  内部方法
    // ================================================================

    /**
     * 探测 Python LangGraph Agent Service 是否可用。
     * 通过调用其 /health 端点判断。
     */
    private boolean isAgentServiceAvailable() {
        try {
            @SuppressWarnings("rawtypes")
            ResponseEntity<Map> resp = restTemplate.getForEntity(
                    agentServiceUrl + "/health", Map.class);
            return resp.getStatusCode().is2xxSuccessful();
        } catch (Exception e) {
            log.debug("Python Agent Service 不可用 ({}), 降级到 Java Orchestrator",
                    e.getMessage());
            return false;
        }
    }

    /**
     * 将 JSON 请求转发到 Python Agent Service，并将上游 SSE 流
     * 以字节级透传方式返回给前端调用方。
     *
     * 使用 RestTemplate.execute() 的 RequestCallback + ResponseExtractor
     * 模式，避免将整个响应体加载到内存。
     */
    private ResponseEntity<StreamingResponseBody> forwardJsonStream(
            String path, Map<String, Object> body) {

        StreamingResponseBody stream = outputStream -> {
            try {
                restTemplate.execute(
                        agentServiceUrl + path,
                        HttpMethod.POST,
                        requestCallback -> {
                            requestCallback.getHeaders()
                                    .setContentType(MediaType.APPLICATION_JSON);
                            ObjectMapper mapper = new ObjectMapper();
                            try (OutputStream os = requestCallback.getBody()) {
                                os.write(mapper.writeValueAsBytes(body));
                            }
                        },
                        clientHttpResponse -> {
                            // 字节级透传上游 SSE 流
                            try (InputStream is = clientHttpResponse.getBody()) {
                                byte[] buf = new byte[8192];
                                int n;
                                while ((n = is.read(buf)) != -1) {
                                    outputStream.write(buf, 0, n);
                                    outputStream.flush();
                                }
                            }
                            return null;
                        }
                );
            } catch (Exception e) {
                log.error("转发到 Agent Service 失败: {}", e.getMessage());
                outputStream.write(("data: {\"error\":\"" + e.getMessage() + "\"}\n\n")
                        .getBytes(StandardCharsets.UTF_8));
                outputStream.flush();
            }
        };

        return ResponseEntity.ok()
                .header(HttpHeaders.CONTENT_TYPE, "text/event-stream")
                .header(HttpHeaders.CACHE_CONTROL, "no-cache")
                .header(HttpHeaders.CONNECTION, "keep-alive")
                .body(stream);
    }

    /**
     * 将 OrchestratorRequest 转换为转发给 Python Agent Service 的请求体。
     * 字段名使用 Python 风格的 snake_case。
     */
    private Map<String, Object> buildForwardBody(OrchestratorRequest request) {
        return Map.of(
                "query", request.getQuery(),
                "session_id", request.getSessionId() != null
                        ? request.getSessionId() : UUID.randomUUID().toString(),
                "mode", request.getMode() != null ? request.getMode() : "auto",
                "file_path", request.getFilePath() != null ? request.getFilePath() : "",
                "file_type", request.getFileType() != null ? request.getFileType() : ""
        );
    }
}