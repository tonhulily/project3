package com.project3.faceantispoof.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandHorizontally
import androidx.compose.animation.expandVertically
import androidx.compose.animation.shrinkHorizontally
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.project3.faceantispoof.Backend
import com.project3.faceantispoof.Decision
import com.project3.faceantispoof.FasViewModel
import com.project3.faceantispoof.Phase
import com.project3.faceantispoof.SessionRule
import com.project3.faceantispoof.Source
import com.project3.faceantispoof.UiState
import kotlin.math.roundToInt

object Palette {
    val LIVE = Color(0xFF1F8F4E)
    val SPOOF = Color(0xFFC62828)
    val WAIT = Color(0xFFB26A00)
    val IDLE = Color(0xFF6B6B6B)
    val UNSURE = Color(0xFFE65100)
    val POINT = Color(0xFFFFD54F)
    val BG = Color(0xFFF3F3F3)
    val VIEW_BG = Color(0xFF1C1C1C)
    val BORDER = Color(0xFFDDDDDD)
}

private val BLUE = Color(0xFF1565C0)
private val ROI_LABELS = linkedMapOf("face" to "Khuôn mặt", "eyes" to "Vùng mắt", "mouth" to "Vùng miệng", "jaw" to "Cằm / cổ")

private val PANEL_WIDTH = 400.dp

/** Main screen: button bar, picture, details panel and result bar. */
@Composable
fun MainScreen(vm: FasViewModel, onCamera: () -> Unit, onPickImage: () -> Unit, onPickVideo: () -> Unit) {
    val st by vm.state.collectAsStateWithLifecycle()
    var detailsOpen by rememberSaveable { mutableStateOf(false) }

    if (st.cameraOn) CameraFeed(st.frontCamera, vm::onCameraFrame, vm::showError)

    BoxWithConstraints(Modifier.fillMaxSize().background(Palette.BG).safeDrawingPadding()) {
        val landscape = maxWidth > maxHeight && maxWidth >= 720.dp
        Column(Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 10.dp)) {
            TopBar(st, vm, landscape, onCamera, onPickImage, onPickVideo)
            Spacer(Modifier.height(10.dp))

            val picture = @Composable { m: Modifier ->
                PictureArea(st, detailsOpen, onCamera, onPickImage, onPickVideo, m)
            }
            if (landscape) {
                Row(Modifier.weight(1f).fillMaxWidth()) {
                    picture(Modifier.weight(1f).fillMaxHeight())
                    AnimatedVisibility(detailsOpen, enter = expandHorizontally(), exit = shrinkHorizontally()) {
                        Row {
                            Spacer(Modifier.width(12.dp))
                            DetailsPanel(st, vm, Modifier.width(PANEL_WIDTH).fillMaxHeight())
                        }
                    }
                }
            } else {
                Column(Modifier.weight(1f).fillMaxWidth()) {
                    picture(Modifier.weight(1f).fillMaxWidth())
                    AnimatedVisibility(detailsOpen, enter = expandVertically(), exit = shrinkVertically()) {
                        Column {
                            Spacer(Modifier.height(12.dp))
                            DetailsPanel(st, vm, Modifier.fillMaxWidth().height(this@BoxWithConstraints.maxHeight * 0.4f))
                        }
                    }
                }
            }

            Spacer(Modifier.height(10.dp))
            ResultBar(st, vm, detailsOpen) { detailsOpen = !detailsOpen }
        }
    }
}

@Composable
private fun TopBar(st: UiState, vm: FasViewModel, landscape: Boolean, onCamera: () -> Unit, onPickImage: () -> Unit,
                   onPickVideo: () -> Unit) {
    val busy = st.loading != null
    val title = @Composable { m: Modifier ->
        Text("Kiểm tra khuôn mặt thật / giả", fontSize = 24.sp, fontWeight = FontWeight.Bold, maxLines = 1,
            overflow = TextOverflow.Ellipsis, modifier = m)
    }
    if (!landscape) {
        Row(Modifier.fillMaxWidth().height(44.dp), verticalAlignment = Alignment.CenterVertically) {
            title(Modifier.weight(1f))
            BackendChip(st)
        }
    }
    Row(Modifier.fillMaxWidth().height(64.dp), verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        if (landscape) {
            title(Modifier.weight(1f))
            BackendChip(st)
        } else {
            Spacer(Modifier.weight(1f))
        }
        BarButton("Camera", Icons.Filled.PhotoCamera, BLUE, !busy && !st.cameraOn, onCamera)
        BarButton("Mở ảnh", Icons.Filled.Image, BLUE, !busy, onPickImage)
        BarButton("Mở video", Icons.Filled.Videocam, BLUE, !busy, onPickVideo)
        if (st.cameraOn) BarButton("Đổi camera", Icons.Filled.Cameraswitch, BLUE, true, vm::switchCamera)
        BarButton("Dừng", Icons.Filled.Stop, Palette.SPOOF, st.cameraOn || st.progress != null, vm::stop)
    }
}

@Composable
private fun BackendChip(st: UiState) {
    val (text, color) = when (st.backend) {
        null -> "Đang tải…" to Palette.IDLE
        Backend.NPU -> "NPU" to Palette.LIVE
        Backend.NPU_PARTIAL -> "NPU + CPU" to Palette.WAIT
        Backend.GPU -> "GPU" to Palette.WAIT
        Backend.CPU -> "CPU" to Palette.IDLE
    }
    Row(Modifier.clip(RoundedCornerShape(20.dp)).border(BorderStroke(1.5.dp, color), RoundedCornerShape(20.dp))
        .padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Icon(Icons.Filled.Memory, null, tint = color, modifier = Modifier.size(22.dp))
        Spacer(Modifier.width(6.dp))
        Text(text, color = color, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun BarButton(text: String, icon: ImageVector, color: Color, enabled: Boolean, onClick: () -> Unit) {
    Button(onClick = onClick, enabled = enabled, modifier = Modifier.height(52.dp), shape = RoundedCornerShape(12.dp),
        colors = ButtonDefaults.buttonColors(containerColor = color)) {
        Icon(icon, null, Modifier.size(24.dp))
        Spacer(Modifier.width(8.dp))
        Text(text, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun PictureArea(st: UiState, detailsOpen: Boolean, onCamera: () -> Unit, onPickImage: () -> Unit,
                        onPickVideo: () -> Unit, modifier: Modifier) {
    val frame = st.frame
    if (frame == null && st.source == Source.NONE || frame == null && st.loading != null) {
        StartCard(st, onCamera, onPickImage, onPickVideo, modifier)
        return
    }
    Box(modifier.clip(RoundedCornerShape(16.dp)).background(Palette.VIEW_BG), contentAlignment = Alignment.Center) {
        if (frame != null) {
            FrameView(frame, st.sourceWidth, st.sourceHeight, st.faces, st.phase, st.verdicts, detailsOpen && st.showPoints, Modifier.fillMaxSize())
        } else {
            CircularProgressIndicator(color = Color.White, modifier = Modifier.size(56.dp))
        }
        st.progress?.let {
            Text(it, color = Color.White, fontSize = 20.sp,
                modifier = Modifier.align(Alignment.TopCenter).padding(14.dp)
                    .background(Color(0x99000000), RoundedCornerShape(10.dp)).padding(horizontal = 14.dp, vertical = 6.dp))
        }
    }
}

@Composable
private fun StartCard(st: UiState, onCamera: () -> Unit, onPickImage: () -> Unit, onPickVideo: () -> Unit,
                      modifier: Modifier) {
    val busy = st.loading != null
    Box(modifier.clip(RoundedCornerShape(16.dp)).background(Color.White)
        .border(1.dp, Palette.BORDER, RoundedCornerShape(16.dp)), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.padding(24.dp)) {
            Text("Kiểm tra khuôn mặt thật hay giả", fontSize = 30.sp, fontWeight = FontWeight.Bold, color = Color(0xFF222222))
            Spacer(Modifier.height(6.dp))
            Text("Phát hiện ảnh in, ảnh trên màn hình và mặt nạ 2D/3D.", fontSize = 18.sp, color = Color(0xFF555555))
            Spacer(Modifier.height(28.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                StartButton("Mở camera", Icons.Filled.PhotoCamera, !busy, onCamera)
                StartButton("Chọn ảnh", Icons.Filled.Image, !busy, onPickImage)
                StartButton("Chọn video", Icons.Filled.Videocam, !busy, onPickVideo)
            }
            st.loading?.let { msg ->
                Spacer(Modifier.height(28.dp))
                CircularProgressIndicator(modifier = Modifier.size(44.dp))
                Spacer(Modifier.height(10.dp))
                Text(msg, fontSize = 16.sp, color = Palette.IDLE, textAlign = TextAlign.Center)
            }
        }
    }
}

@Composable
private fun StartButton(text: String, icon: ImageVector, enabled: Boolean, onClick: () -> Unit) {
    Button(onClick = onClick, enabled = enabled, modifier = Modifier.size(width = 190.dp, height = 110.dp),
        shape = RoundedCornerShape(16.dp), colors = ButtonDefaults.buttonColors(containerColor = BLUE)) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(icon, null, Modifier.size(36.dp))
            Spacer(Modifier.height(6.dp))
            Text(text, fontSize = 19.sp, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun ResultBar(st: UiState, vm: FasViewModel, detailsOpen: Boolean, onToggleDetails: () -> Unit) {
    val (color, title, sub) = resultText(st, vm)
    Row(Modifier.fillMaxWidth().heightIn(min = 84.dp).clip(RoundedCornerShape(16.dp)).background(Color.White)
        .border(1.dp, Palette.BORDER, RoundedCornerShape(16.dp)).padding(horizontal = 14.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Text(title, color = Color.White, fontSize = 26.sp, fontWeight = FontWeight.Bold, maxLines = 1,
            modifier = Modifier.widthIn(min = 200.dp).clip(RoundedCornerShape(12.dp)).background(color)
                .padding(horizontal = 22.dp, vertical = 10.dp), textAlign = TextAlign.Center)
        Text(sub, fontSize = 19.sp, color = Color(0xFF333333), maxLines = 3, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f))
        if (st.source != Source.NONE) {
            OutlinedButton(onClick = vm::retry, enabled = st.loading == null, modifier = Modifier.height(56.dp),
                shape = RoundedCornerShape(12.dp)) {
                Icon(Icons.Filled.Refresh, null)
                Spacer(Modifier.width(6.dp))
                Text("Kiểm tra lại", fontSize = 18.sp)
            }
        }
        OutlinedButton(onClick = onToggleDetails, modifier = Modifier.height(56.dp), shape = RoundedCornerShape(12.dp)) {
            Text(if (detailsOpen) "Thu gọn" else "Chi tiết", fontSize = 18.sp)
            Spacer(Modifier.width(4.dp))
            Icon(if (detailsOpen) Icons.AutoMirrored.Filled.KeyboardArrowLeft else Icons.AutoMirrored.Filled.KeyboardArrowRight, null)
        }
    }
}

private fun why(r: SessionRule.Result): String = when (r.decision) {
    Decision.LIVE -> "${r.live}/${r.n} khung giống người thật (cần ≥ ${r.need})."
    Decision.UNSURE -> "Các vùng mặt mâu thuẫn nhau ở ${r.conflicts}/${r.n} khung. " +
        "Đổi góc nhìn, ánh sáng hoặc tháo kính rồi bấm Kiểm tra lại."
    Decision.SPOOF -> "Chỉ ${r.live}/${r.n} khung giống người thật (cần ≥ ${r.need}). " +
        "Nếu là người thật, bấm Kiểm tra lại."
}

private fun resultText(st: UiState, vm: FasViewModel): Triple<Color, String, String> {
    val v = st.primaryVerdict
    val all = if (st.cameraOn) st.faces.mapNotNull { st.verdicts[it.id] } else st.verdicts.values
    val nSpoof = all.count { it.decision == Decision.SPOOF }
    val nUnsure = all.count { it.decision == Decision.UNSURE }
    val minPx = vm.cfg.decideMinEyeDistance.roundToInt()
    val tooSmall = st.primary?.let { "Hai mắt cách ${it.face.eyeDistance.roundToInt()} px, cần ≥ $minPx px. " } ?: ""
    val tail = if (st.progress != null) " · ${st.progress.lowercase()}" else ""
    val perFrame = st.lastMs?.let { "Mỗi khuôn mặt mất khoảng ${"%.1f".format(it / 1000f)} giây trên máy này." } ?: "Vui lòng đợi…"
    return when {
        st.error != null -> Triple(Palette.SPOOF, "Có lỗi", st.error)
        st.loading != null -> Triple(Palette.IDLE, "Đang tải", st.loading.replace('\n', ' '))
        st.source == Source.NONE -> Triple(Palette.IDLE, "Chưa có kết quả", "Chọn Camera, ảnh hoặc video để kiểm tra.")
        st.cameraOn && st.phase == Phase.NO_FACE ->
            Triple(Palette.IDLE, "Không thấy mặt", "Nhìn thẳng vào camera.")
        st.cameraOn && st.phase == Phase.TOO_SMALL ->
            Triple(Palette.WAIT, "Mặt quá nhỏ", "${tooSmall}Lại gần camera hơn.")
        all.size > 1 -> Triple(
            when { nSpoof > 0 -> Palette.SPOOF; nUnsure > 0 -> Palette.UNSURE; else -> Palette.LIVE },
            when { nSpoof > 0 -> "CÓ GIẢ MẠO"; nUnsure > 0 -> "KHÔNG CHẮC"; else -> "TẤT CẢ THẬT" },
            "${all.size} khuôn mặt: ${all.size - nSpoof - nUnsure} thật, $nSpoof giả mạo" +
                (if (nUnsure > 0) ", $nUnsure không chắc chắn" else "") + tail,
        )
        v != null -> when (v.decision) {
            Decision.LIVE -> Triple(Palette.LIVE, "MẶT THẬT", why(v.result) + tail)
            Decision.UNSURE -> Triple(Palette.UNSURE, "KHÔNG CHẮC", why(v.result) + tail)
            Decision.SPOOF -> Triple(Palette.SPOOF, "GIẢ MẠO", why(v.result) + tail)
        }
        st.progress != null -> Triple(Palette.WAIT, "Đang kiểm tra", "${st.progress} $perFrame")
        st.finished && st.primary != null && !st.primary!!.face.bigEnough ->
            Triple(Palette.WAIT, "Mặt quá nhỏ", "${tooSmall}Dùng ảnh/video có khuôn mặt lớn hơn.")
        st.finished -> Triple(Palette.IDLE, "Không thấy mặt", when (st.source) {
            Source.CAMERA -> "Chưa chấm được khuôn mặt nào. Bấm Camera để thử lại."
            Source.VIDEO -> "Không tìm thấy khuôn mặt đủ lớn trong video."
            else -> "Không tìm thấy khuôn mặt đủ lớn trong ảnh."
        })
        st.cameraOn -> Triple(Palette.WAIT, "Đang kiểm tra…", "Giữ yên khuôn mặt vài giây.")
        else -> Triple(Palette.WAIT, "Đang kiểm tra", perFrame)
    }
}

@Composable
private fun DetailsPanel(st: UiState, vm: FasViewModel, modifier: Modifier) {
    val cfg = vm.cfg
    val v = st.primaryVerdict
    val many = st.faces.size > 1 || st.verdicts.size > 1
    Column(modifier.clip(RoundedCornerShape(16.dp)).background(Color.White)
        .border(1.dp, Palette.BORDER, RoundedCornerShape(16.dp)).verticalScroll(rememberScrollState())
        .padding(horizontal = 18.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        val rule = cfg.session
        val t = rule.t.toFloat()
        Heading("Xác suất giả mạo (trung bình)")
        Bar(v?.prob ?: 0f, when (v?.decision) {
            null -> Palette.IDLE
            Decision.SPOOF -> Palette.SPOOF
            Decision.UNSURE -> Palette.UNSURE
            Decision.LIVE -> Palette.LIVE
        }, t)
        Line(if (v == null) "Chưa có lần chấm nào." else
            "${pct1(v.prob)}  (một khung tính là thật khi < ${pct1(t)})" +
                if (many) " · khuôn mặt 1 (lớn nhất)" else "")
        if (v != null) Line("Khung giống thật: ${v.result.live}/${v.result.n}, cần ≥ ${v.result.need} " +
            "(${(rule.q * 100).roundToInt()}%). Khung có vùng mặt mâu thuẫn: ${v.result.conflicts}.")

        Heading("Mức nghi giả mạo theo từng vùng")
        Line("Càng cao càng giống giả mạo (khi chỉ nhìn riêng vùng đó). Kết luận dùng cả 4 vùng.")
        for ((k, label) in ROI_LABELS) {
            val x = v?.rois?.get(k)
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(label, fontSize = 16.sp, modifier = Modifier.width(104.dp))
                Box(Modifier.weight(1f)) {
                    Bar(x ?: 0f, if (x == null) Palette.IDLE else if (x >= 0.5f) Palette.SPOOF else Palette.LIVE, null)
                }
                Text(if (x == null) "–" else "${(x * 100).roundToInt()}%", fontSize = 16.sp,
                    textAlign = TextAlign.End, modifier = Modifier.width(52.dp))
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Hiện điểm mắt, mũi, miệng trên hình", fontSize = 16.sp, modifier = Modifier.weight(1f))
            Switch(checked = st.showPoints, onCheckedChange = { vm.togglePoints() })
        }

        Heading("Phiên kiểm tra")
        val basis = when (st.source) {
            Source.CAMERA -> "${rule.frames} lần chấm gần nhất, cập nhật liên tục"
            Source.VIDEO -> "${v?.result?.n ?: 0} khung đã chấm"
            Source.IMAGE -> "1 ảnh"
            Source.NONE -> "–"
        }
        Line("Kết luận: $basis${if (many) " (mỗi khuôn mặt)" else ""}")
        Line("Luật phiên: FAR mục tiêu ${(rule.farTarget * 100).roundToInt()}% (t = ${"%.3f".format(rule.t)}, " +
            "q = ${(rule.q * 100).roundToInt()}%)")
        Line("Thời gian chấm: ${st.lastMs?.let { "$it ms/lần/khuôn mặt" } ?: "–"}")
        if (st.frame != null) Line("Độ phân giải: ${st.sourceWidth}×${st.sourceHeight}")
        st.primary?.let {
            Line("Cỡ khuôn mặt 1: hai mắt cách ${it.face.eyeDistance.roundToInt()} px " +
                "(cần ≥ ${cfg.decideMinEyeDistance.roundToInt()} px để kết luận)")
        }
        if (many) {
            st.faces.forEachIndexed { i, tf ->
                val fv = st.verdicts[tf.id]
                Line("Khuôn mặt ${i + 1}: " + when {
                    !tf.face.bigEnough -> "quá nhỏ"
                    fv == null -> "chưa có kết quả"
                    else -> when (fv.decision) {
                        Decision.LIVE -> "Thật"
                        Decision.UNSURE -> "Không chắc chắn"
                        Decision.SPOOF -> "Giả mạo"
                    } + ": ${fv.result.live}/${fv.result.n} khung giống thật"
                })
            }
        }

        Heading("Bộ xử lý")
        Line("Đang dùng: ${st.backend?.label ?: "đang tải…"}")
        Line("Thiết bị: ${vm.device}")
        if (st.compileSeconds > 0) Line("Lần đầu biên dịch cho NPU mất ${st.compileSeconds} giây (đã lưu lại).")
        if (st.backendNote.isNotEmpty()) Line(st.backendNote)

        Heading("Độ chính xác (người/mặt nạ chưa từng thấy)")
        Line("Theo phiên (luật đang dùng): ${cfg.sessionTest}")
        for ((lvl, name) in listOf("video" to "Theo video, ngưỡng EER", "frame" to "Theo từng ảnh, ngưỡng EER")) {
            cfg.test[lvl]?.let { (acc, apcer, bpcer) ->
                Line("$name: ${pct1(acc)} · tấn công lọt ${pct1(apcer)} · người thật bị từ chối ${pct1(bpcer)}")
            }
        }
        Spacer(Modifier.height(6.dp))
    }
}

@Composable
private fun Heading(text: String) =
    Text(text, fontSize = 18.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 8.dp))

@Composable
private fun Line(text: String) = Text(text, fontSize = 16.sp, color = Color(0xFF444444))

@Composable
private fun Bar(value: Float, color: Color, marker: Float?) {
    Canvas(Modifier.fillMaxWidth().height(14.dp).clip(RoundedCornerShape(7.dp))) {
        drawRect(Color(0xFFE6E6E6))
        drawRect(color, size = Size(size.width * value.coerceIn(0f, 1f), size.height))
        marker?.let { drawRect(Color.Black, Offset(size.width * it - 1.5.dp.toPx(), 0f), Size(3.dp.toPx(), size.height)) }
    }
}

private fun pct1(x: Float) = "%.1f%%".format(x * 100)
