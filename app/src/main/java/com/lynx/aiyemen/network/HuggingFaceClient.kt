package com.lynx.aiyemen.network

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import com.lynx.aiyemen.model.HfModelInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

object HuggingFaceClient {

    private const val CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
    private const val HF_INFERENCE_BASE = "https://router.huggingface.co/hf-inference/models/"
    private const val HUB_API = "https://huggingface.co/api/models"
    private const val FREE_CHAT_URL = "https://text.pollinations.ai/openai"
    private const val FREE_IMAGE_BASE = "https://image.pollinations.ai/prompt/"

    suspend fun fetchFreeModels(query: String = ""): List<HfModelInfo> = withContext(Dispatchers.IO) {
        val list = mutableListOf<HfModelInfo>()
        try {
            val conn = (URL("https://text.pollinations.ai/models").openConnection() as HttpURLConnection).apply {
                connectTimeout = 7000; readTimeout = 9000
            }
            val arr = JSONArray(conn.inputStream.bufferedReader().readText())
            conn.disconnect()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i)
                val name = obj?.optString("name", "")?.ifBlank { obj.optString("id", "") } ?: arr.optString(i, "")
                if (name.isNotBlank()) {
                    list.add(HfModelInfo("free-text/$name", "text-generation (مجاني 🆓)", 999999L, 999L))
                }
            }
        } catch (_: Exception) {}
        try {
            val conn = (URL("https://image.pollinations.ai/models").openConnection() as HttpURLConnection).apply {
                connectTimeout = 7000; readTimeout = 9000
            }
            val arr = JSONArray(conn.inputStream.bufferedReader().readText())
            conn.disconnect()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i)
                val name = obj?.optString("name", "")?.ifBlank { obj.optString("id", "") } ?: arr.optString(i, "")
                if (name.isNotBlank()) {
                    list.add(HfModelInfo("free-img/$name", "text-to-image (مجاني 🆓)", 999999L, 999L))
                }
            }
        } catch (_: Exception) {}
        if (list.isEmpty()) {
            list.add(HfModelInfo("free-text/openai", "text-generation (مجاني 🆓)", 999999L, 999L))
            list.add(HfModelInfo("free-text/mistral", "text-generation (مجاني 🆓)", 888888L, 888L))
            list.add(HfModelInfo("free-text/llama", "text-generation (مجاني 🆓)", 850000L, 850L))
            list.add(HfModelInfo("free-img/flux", "text-to-image (مجاني 🆓)", 999999L, 999L))
            list.add(HfModelInfo("free-img/turbo", "text-to-image (مجاني 🆓)", 777777L, 777L))
        }
        val q = query.trim().lowercase()
        if (q.isEmpty()) list else list.filter { it.id.lowercase().contains(q) || it.task.lowercase().contains(q) }
    }

    suspend fun searchModels(query: String, taskFilter: String): List<HfModelInfo> = withContext(Dispatchers.IO) {
        val list = mutableListOf<HfModelInfo>()
        try {
            val sb = StringBuilder("$HUB_API?sort=downloads&direction=-1&limit=30")
            if (query.isNotBlank()) sb.append("&search=").append(URLEncoder.encode(query.trim(), "UTF-8"))
            if (taskFilter.isNotBlank() && taskFilter != "ALL") sb.append("&filter=").append(URLEncoder.encode(taskFilter, "UTF-8"))
            val conn = (URL(sb.toString()).openConnection() as HttpURLConnection).apply {
                connectTimeout = 8000
                readTimeout = 10000
            }
            val text = conn.inputStream.bufferedReader().readText()
            conn.disconnect()
            val arr = JSONArray(text)
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                val id = obj.optString("id", "")
                if (id.isNotBlank()) {
                    list.add(
                        HfModelInfo(
                            id = id,
                            task = obj.optString("pipeline_tag", "general"),
                            downloads = obj.optLong("downloads", 0L),
                            likes = obj.optLong("likes", 0L)
                        )
                    )
                }
            }
        } catch (_: Exception) {
        }
        list
    }

    suspend fun searchWebDuckDuckGo(query: String): String = withContext(Dispatchers.IO) {
        try {
            val enc = URLEncoder.encode(query.take(150), "UTF-8")
            val conn = (URL("https://api.duckduckgo.com/?q=$enc&format=json&no_html=1").openConnection() as HttpURLConnection).apply {
                connectTimeout = 6000; readTimeout = 8000
                setRequestProperty("User-Agent", "AIYemen/2.3")
            }
            val body = conn.inputStream.bufferedReader().readText()
            conn.disconnect()
            val obj = JSONObject(body)
            val abs = obj.optString("AbstractText", "").trim()
            val rel = obj.optJSONArray("RelatedTopics")
            val sb = StringBuilder()
            if (abs.isNotBlank()) sb.append(abs).append("\n")
            if (rel != null) {
                for (i in 0 until minOf(4, rel.length())) {
                    val t = rel.optJSONObject(i)?.optString("Text", "").orEmpty()
                    if (t.isNotBlank()) sb.append("- ").append(t).append("\n")
                }
            }
            sb.toString().trim()
        } catch (_: Exception) {
            ""
        }
    }

    suspend fun chatStream(
        token: String,
        model: String,
        systemPrompt: String,
        userPrompt: String,
        temperature: Double = 0.4,
        history: List<Pair<Boolean, String>> = emptyList(),
        groqKey: String = "",
        openRouterKey: String = "",
        onToken: suspend (String) -> Unit
    ): Result<String> = withContext(Dispatchers.IO) {
        if (token.isBlank() || model.startsWith("free-text/")) {
            if (groqKey.isNotBlank() && !model.startsWith("free-text/")) {
                val gRes = callOpenAiCompatible("https://api.groq.com/openai/v1/chat/completions", groqKey, "llama-3.3-70b-versatile", systemPrompt, userPrompt, temperature, history)
                if (gRes.isSuccess) {
                    val txt = "⚡ (Groq Free)\n\n" + gRes.getOrThrow()
                    withContext(Dispatchers.Main) { onToken(txt) }
                    return@withContext Result.success(txt)
                }
            }
            if (openRouterKey.isNotBlank() && !model.startsWith("free-text/")) {
                val oRes = callOpenAiCompatible("https://openrouter.ai/api/v1/chat/completions", openRouterKey, "deepseek/deepseek-chat-v3-0324:free", systemPrompt, userPrompt, temperature, history)
                if (oRes.isSuccess) {
                    val txt = "🌐 (OpenRouter Free)\n\n" + oRes.getOrThrow()
                    withContext(Dispatchers.Main) { onToken(txt) }
                    return@withContext Result.success(txt)
                }
            }
            val freeRes = freePollinationsChat(systemPrompt, userPrompt, temperature, history)
            val txt = freeRes.getOrElse { offlineSmartAssistant(userPrompt) }
            withContext(Dispatchers.Main) { onToken(txt) }
            return@withContext Result.success(txt)
        }
        try {
            val payload = JSONObject().apply {
                put("model", model)
                put("max_tokens", 1400)
                put("temperature", temperature)
                put("stream", true)
                put("messages", JSONArray().apply {
                    put(JSONObject().put("role", "system").put("content", systemPrompt))
                    for ((isU, txt) in history) {
                        put(JSONObject().put("role", if (isU) "user" else "assistant").put("content", txt.take(4000)))
                    }
                    put(JSONObject().put("role", "user").put("content", userPrompt))
                })
            }
            val conn = (URL(CHAT_URL).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10000
                readTimeout = 45000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            val code = conn.responseCode
            if (code !in 200..299) {
                val err = conn.errorStream?.bufferedReader()?.readText().orEmpty()
                conn.disconnect()
                if (code == 402) {
                    val freeRes = freePollinationsChat(systemPrompt, userPrompt, temperature)
                    val txt = if (freeRes.isSuccess) {
                        "🌐 (الوضع المجاني التلقائي)\n\n" + freeRes.getOrThrow()
                    } else {
                        "⚠️ نفد رصيد Hugging Face المجاني، وتعذر الوصول للمزوّد المجاني مؤقتاً (${freeRes.exceptionOrNull()?.message})."
                    }
                    withContext(Dispatchers.Main) { onToken(txt) }
                    return@withContext Result.success(txt)
                }
                if (err.contains("not a chat model", true) || err.contains("model_not_supported", true)) {
                    return@withContext Result.failure(Exception("⚠️ النموذج '$model' مخصص للوسائط أو الأوزان (مثل ComfyUI) وليس نموذج دردشة نصية. اختر نموذجاً من شريط النماذج المثبتة أو فلتر (نصوص LLM)."))
                }
                return@withContext Result.failure(Exception("HTTP $code: $err"))
            }
            val full = StringBuilder()
            val reader = BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8))
            var line: String?
            while (reader.readLine().also { line = it } != null) {
                val l = line?.trim().orEmpty()
                if (!l.startsWith("data:")) continue
                val data = l.removePrefix("data:").trim()
                if (data == "[DONE]") break
                try {
                    val obj = JSONObject(data)
                    val delta = obj.optJSONArray("choices")?.optJSONObject(0)?.optJSONObject("delta")?.optString("content", "").orEmpty()
                    if (delta.isNotEmpty()) {
                        full.append(delta)
                        val snap = full.toString()
                        withContext(Dispatchers.Main) { onToken(snap) }
                    }
                } catch (_: Exception) {
                }
            }
            reader.close()
            conn.disconnect()
            Result.success(full.toString().trim())
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun chat(
        token: String,
        model: String,
        systemPrompt: String,
        userPrompt: String,
        temperature: Double = 0.4
    ): Result<String> = withContext(Dispatchers.IO) {
        if (token.isBlank() || model.startsWith("free-text/")) {
            val freeRes = freePollinationsChat(systemPrompt, userPrompt, temperature)
            return@withContext Result.success(freeRes.getOrElse { offlineSmartAssistant(userPrompt) })
        }
        try {
            val payload = JSONObject().apply {
                put("model", model)
                put("max_tokens", 1200)
                put("temperature", temperature)
                put("messages", JSONArray().apply {
                    put(JSONObject().put("role", "system").put("content", systemPrompt))
                    put(JSONObject().put("role", "user").put("content", userPrompt))
                })
            }
            val conn = (URL(CHAT_URL).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10000
                readTimeout = 35000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            val code = conn.responseCode
            val body = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.readText().orEmpty()
            conn.disconnect()
            if (code !in 200..299) {
                if (code == 402) {
                    val freeRes = freePollinationsChat(systemPrompt, userPrompt, temperature)
                    if (freeRes.isSuccess) return@withContext freeRes
                }
                if (body.contains("not a chat model", true) || body.contains("model_not_supported", true)) {
                    return@withContext Result.failure(Exception("⚠️ النموذج '$model' ليس نموذج دردشة نصية. اختر نموذجاً مثل Qwen/Qwen2.5-72B-Instruct."))
                }
                return@withContext Result.failure(Exception("HTTP $code: $body"))
            }
            val content = JSONObject(body).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
            Result.success(content.trim())
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun fetchUrlText(urlStr: String): String = withContext(Dispatchers.IO) {
        try {
            val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                connectTimeout = 8000
                readTimeout = 10000
                setRequestProperty("User-Agent", "AIYemen/2.0")
            }
            val html = conn.inputStream.bufferedReader().readText()
            conn.disconnect()
            html.replace(Regex("<script[^>]*>[\\s\\S]*?</script>"), " ")
                .replace(Regex("<style[^>]*>[\\s\\S]*?</style>"), " ")
                .replace(Regex("<[^>]+>"), " ")
                .replace(Regex("\\s+"), " ")
                .trim()
                .take(8000)
        } catch (e: Exception) {
            ""
        }
    }

    suspend fun analyzeImagesWithVision(
        token: String,
        visionModel: String,
        bitmaps: List<Bitmap>,
        prompt: String
    ): Result<String> = withContext(Dispatchers.IO) {
        if (token.isBlank()) return@withContext freePollinationsVision(bitmaps, prompt)
        try {
            val contentArr = JSONArray().apply {
                put(JSONObject().put("type", "text").put("text", prompt))
                for (bmp in bitmaps) {
                    val scaled = scaleBitmap(bmp, 768)
                    val baos = ByteArrayOutputStream()
                    scaled.compress(Bitmap.CompressFormat.JPEG, 82, baos)
                    val b64 = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
                    put(JSONObject().apply {
                        put("type", "image_url")
                        put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$b64"))
                    })
                }
            }
            val payload = JSONObject().apply {
                put("model", visionModel)
                put("max_tokens", 900)
                put("messages", JSONArray().apply {
                    put(JSONObject().put("role", "user").put("content", contentArr))
                })
            }
            val conn = (URL(CHAT_URL).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 12000
                readTimeout = 45000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            val code = conn.responseCode
            val body = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.readText().orEmpty()
            conn.disconnect()
            if (code !in 200..299) {
                if (code == 402) return@withContext freePollinationsVision(bitmaps, prompt)
                return@withContext Result.failure(Exception("HTTP $code: $body"))
            }
            val content = JSONObject(body).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
            Result.success(content.trim())
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun generateImage(token: String, model: String, prompt: String): Result<Bitmap> = withContext(Dispatchers.IO) {
        if (token.isBlank() || model.startsWith("free-img/")) return@withContext freePollinationsImage(prompt)
        try {
            val payload = JSONObject().put("inputs", prompt).toString()
            val conn = (URL(HF_INFERENCE_BASE + model.trim()).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 12000
                readTimeout = 60000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload) }
            val code = conn.responseCode
            if (code !in 200..299) {
                val err = conn.errorStream?.bufferedReader()?.readText().orEmpty()
                conn.disconnect()
                if (code == 402) return@withContext freePollinationsImage(prompt)
                return@withContext Result.failure(Exception("HTTP $code: $err"))
            }
            val bytes = conn.inputStream.readBytes()
            conn.disconnect()
            val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                ?: return@withContext Result.failure(Exception("تعذر فك ترميز الصورة."))
            Result.success(bmp)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun transcribeAudio(token: String, model: String, audioBytes: ByteArray, mimeType: String): Result<String> = withContext(Dispatchers.IO) {
        if (token.isBlank()) return@withContext Result.failure(Exception("أدخل رمز Hugging Face (hf_...) من الإعدادات لتفريغ الصوت."))
        try {
            val conn = (URL(HF_INFERENCE_BASE + model.trim()).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 12000
                readTimeout = 45000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
                setRequestProperty("Content-Type", mimeType)
            }
            conn.outputStream.use { it.write(audioBytes) }
            val code = conn.responseCode
            val body = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.readText().orEmpty()
            conn.disconnect()
            if (code !in 200..299) {
                if (code == 402) return@withContext Result.failure(Exception("⚠️ نفد رصيد Hugging Face الشهري المجاني لنماذج الصوت (Whisper). أدخل رمز HF جديداً من الإعدادات أو استخدم النطق الصوتي المحلي."))
                return@withContext Result.failure(Exception("HTTP $code: $body"))
            }
            val text = try { JSONObject(body).optString("text", body) } catch (_: Exception) { body }
            Result.success(text.trim())
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun generateVideoBytes(token: String, model: String, prompt: String): Result<ByteArray> = withContext(Dispatchers.IO) {
        if (token.isBlank()) return@withContext Result.failure(Exception("أدخل رمز Hugging Face (hf_...) من الإعدادات لتوليد الفيديو."))
        try {
            val payload = JSONObject().put("inputs", prompt).toString()
            val conn = (URL(HF_INFERENCE_BASE + model.trim()).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 15000
                readTimeout = 90000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${token.trim()}")
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload) }
            val code = conn.responseCode
            if (code !in 200..299) {
                val err = conn.errorStream?.bufferedReader()?.readText().orEmpty()
                conn.disconnect()
                if (code == 402) return@withContext Result.failure(Exception("⚠️ نفد رصيد Hugging Face الشهري المجاني لتوليد الفيديو. يمكنك استخدام «تحليل فيديو 🎞️» مجاناً عبر الوضع التلقائي!"))
                return@withContext Result.failure(Exception("HTTP $code: $err"))
            }
            val bytes = conn.inputStream.readBytes()
            conn.disconnect()
            Result.success(bytes)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private fun callOpenAiCompatible(
        endpoint: String,
        apiKey: String,
        model: String,
        systemPrompt: String,
        userPrompt: String,
        temperature: Double,
        history: List<Pair<Boolean, String>> = emptyList()
    ): Result<String> {
        return try {
            val payload = JSONObject().apply {
                put("model", model)
                put("temperature", temperature)
                put("messages", JSONArray().apply {
                    put(JSONObject().put("role", "system").put("content", systemPrompt))
                    for ((isU, txt) in history) {
                        put(JSONObject().put("role", if (isU) "user" else "assistant").put("content", txt.take(4000)))
                    }
                    put(JSONObject().put("role", "user").put("content", userPrompt))
                })
            }
            val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10000
                readTimeout = 30000
                doOutput = true
                setRequestProperty("Authorization", "Bearer ${apiKey.trim()}")
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            val code = conn.responseCode
            val body = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.readText().orEmpty()
            conn.disconnect()
            if (code !in 200..299) return Result.failure(Exception("HTTP $code: $body"))
            val content = JSONObject(body).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
            Result.success(content.trim())
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private fun freePollinationsChat(systemPrompt: String, userPrompt: String, temperature: Double, history: List<Pair<Boolean, String>> = emptyList()): Result<String> {
        val candidates = listOf("openai", "mistral", "llama", "qwen-coder")
        var lastErr: Exception? = null
        for (cand in candidates) {
            try {
                val payload = JSONObject().apply {
                    put("model", cand)
                    put("temperature", temperature)
                    put("messages", JSONArray().apply {
                        put(JSONObject().put("role", "system").put("content", systemPrompt))
                        for ((isU, txt) in history) {
                            put(JSONObject().put("role", if (isU) "user" else "assistant").put("content", txt.take(4000)))
                        }
                        put(JSONObject().put("role", "user").put("content", userPrompt))
                    })
                }
                val conn = (URL(FREE_CHAT_URL).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 9000
                    readTimeout = 30000
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                }
                OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.readText().orEmpty()
                conn.disconnect()
                if (code in 200..299) {
                    val content = JSONObject(body).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content").trim()
                    if (content.isNotBlank()) return Result.success(content)
                }
            } catch (e: Exception) {
                lastErr = e
            }
        }
        return try {
            val enc = URLEncoder.encode(userPrompt.take(800), "UTF-8").replace("+", "%20")
            val conn = (URL("https://text.pollinations.ai/$enc").openConnection() as HttpURLConnection).apply {
                connectTimeout = 10000
                readTimeout = 25000
            }
            val txt = conn.inputStream.bufferedReader().readText().trim()
            conn.disconnect()
            if (txt.isNotBlank()) Result.success(txt) else Result.failure(lastErr ?: Exception("تعذر الاتصال بالمزود المجاني"))
        } catch (e: Exception) {
            Result.failure(lastErr ?: e)
        }
    }

    private fun freePollinationsVision(bitmaps: List<Bitmap>, prompt: String): Result<String> {
        return try {
            val contentArr = JSONArray().apply {
                put(JSONObject().put("type", "text").put("text", prompt))
                for (bmp in bitmaps.take(2)) {
                    val scaled = scaleBitmap(bmp, 512)
                    val baos = ByteArrayOutputStream()
                    scaled.compress(Bitmap.CompressFormat.JPEG, 78, baos)
                    val b64 = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
                    put(JSONObject().apply {
                        put("type", "image_url")
                        put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$b64"))
                    })
                }
            }
            val payload = JSONObject().apply {
                put("model", "openai")
                put("messages", JSONArray().apply {
                    put(JSONObject().put("role", "user").put("content", contentArr))
                })
            }
            val conn = (URL(FREE_CHAT_URL).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 12000
                readTimeout = 45000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            val code = conn.responseCode
            val body = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.readText().orEmpty()
            conn.disconnect()
            if (code !in 200..299) return Result.failure(Exception("HTTP $code: $body"))
            val content = JSONObject(body).getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
            Result.success("🌐 (تحليل الرؤية المجاني)\n\n" + content.trim())
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private fun freePollinationsImage(prompt: String): Result<Bitmap> {
        return try {
            val encoded = URLEncoder.encode(prompt, "UTF-8").replace("+", "%20")
            val url = "$FREE_IMAGE_BASE$encoded?width=1024&height=1024&model=flux&nologo=true"
            val conn = (URL(url).openConnection() as HttpURLConnection).apply {
                connectTimeout = 12000
                readTimeout = 60000
            }
            val bytes = conn.inputStream.readBytes()
            conn.disconnect()
            val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                ?: return Result.failure(Exception("تعذر فك ترميز الصورة المجانية."))
            Result.success(bmp)
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private fun offlineSmartAssistant(prompt: String): String {
        val words = prompt.trim().split(Regex("\\s+")).count { it.isNotEmpty() }
        return "🤖 الوضع المحلي (بدون رمز Hugging Face):\n• تم استلام نصك ($words كلمة).\n• لتشغيل الدردشة السحابية مع Qwen وLlama وDeepSeek وتوليد الصور والفيديو، أدخل رمز Hugging Face المجاني (hf_...) في تبويب الإعدادات."
    }

    private fun scaleBitmap(src: Bitmap, maxDim: Int): Bitmap {
        val w = src.width
        val h = src.height
        if (w <= maxDim && h <= maxDim) return src
        val ratio = maxDim.toFloat() / maxOf(w, h)
        return Bitmap.createScaledBitmap(src, (w * ratio).toInt().coerceAtLeast(1), (h * ratio).toInt().coerceAtLeast(1), true)
    }
}
