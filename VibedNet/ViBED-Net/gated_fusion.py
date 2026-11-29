# -*- coding: utf-8 -*-
"""
gated_fusion.py
================
Hợp nhất đa luồng bằng CỔNG TRỌNG SỐ HỌC ĐƯỢC, thay cho phép nối thẳng
`torch.cat([out_full, out_face, out_physio], dim=1)`.

VẤN ĐỀ CẦN GIẢI (đo 2026-09-12/13):
  YawDD — chỉ luồng eye .............. 0.8257 ±0.0064
          3 luồng nối thẳng .......... 0.5952 ±0.0829
          chỉ ngoại hình (full+face) . 0.4031  (DƯỚI baseline 0.4821)
  DAiSEE — eye stats-80 .............. 0.5311
           eye stats + face deep ..... 0.4173  (gộp làm HỎNG)

Luồng ngoại hình không chỉ vô dụng mà còn KÉO TỤT và gây bất ổn (độ lệch chuẩn
0.083 so với 0.006 của physio-only). Nhưng bỏ hẳn luồng bằng tay thì mỗi dataset
lại có một kiến trúc khác nhau, không so sánh ngang hàng được trong báo cáo.

GIẢI PHÁP: giữ nguyên KIẾN TRÚC 3 LUỒNG, nhưng cho mô hình TỰ HỌC trọng số mỗi luồng
qua softmax. Trên YawDD cổng sẽ tự đẩy alpha_physio -> ~1; trên DAiSEE/UTA nó tự tìm
tỷ lệ phù hợp. Ba lợi ích:
  1. Vẫn là model 3 luồng -> bảng kết quả 3 dataset so sánh được.
  2. Trọng số do DỮ LIỆU quyết định, không phải ta chỉnh tay -> không bị vặn là
     "chọn cấu hình cho ra số đẹp".
  3. **alpha học được trở thành KẾT QUẢ NGHIÊN CỨU**: bảng alpha của UTA / DAiSEE / YawDD
     cho thấy mỗi tác vụ dựa vào giác quan nào.
"""
import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    """
    Cổng softmax TĨNH: một hệ số alpha cho mỗi luồng, dùng chung cho mọi mẫu.
    Tĩnh (thay vì theo từng mẫu) là có chủ đích — alpha đọc được trực tiếp thành
    một con số cho mỗi dataset, đưa thẳng vào bảng luận văn.

    Đầu ra vẫn là vector NỐI (đã nhân trọng số) nên MLP phía sau giữ nguyên
    kích thước đầu vào `sum(hiddens)` — thay vào code cũ không phải sửa gì khác.
    """

    def __init__(self, n_streams, tau=1.0, init_logits=None):
        super().__init__()
        if init_logits is None:
            init = torch.zeros(n_streams)      # khởi tạo ĐỀU: alpha = 1/n mỗi luồng
        else:
            init = torch.as_tensor(init_logits, dtype=torch.float32)
        self.logits = nn.Parameter(init)
        self.tau = tau

    def alphas(self):
        """Trọng số hiện tại của các luồng (tổng = 1). Dùng để in ra báo cáo."""
        return torch.softmax(self.logits / self.tau, dim=0)

    def forward(self, feats):
        """feats: list các tensor (B, h_i) -> (tensor (B, sum(h_i)), alpha (n_streams,))"""
        a = self.alphas()
        return torch.cat([a[i] * f for i, f in enumerate(feats)], dim=1), a


class ModalityDropout(nn.Module):
    """
    Zero-out ngẫu nhiên MỘT luồng khi train (xác suất p).

    Vì sao cần: nếu không có nó, cổng dễ khoá sớm vào luồng học nhanh nhất TRƯỚC KHI
    các luồng khác kịp học gì — một dạng "rich get richer". Modality dropout buộc mô
    hình phải dùng được từng luồng riêng lẻ, nên alpha cuối cùng phản ánh giá trị THẬT
    của mỗi luồng chứ không phải thứ tự hội tụ.

    Không bao giờ bỏ hết mọi luồng cùng lúc.
    """

    def __init__(self, p=0.2):
        super().__init__()
        self.p = p

    def forward(self, feats):
        if not self.training or self.p <= 0 or len(feats) < 2:
            return feats
        if torch.rand(1).item() >= self.p:
            return feats
        k = int(torch.randint(len(feats), (1,)).item())
        return [torch.zeros_like(f) if i == k else f for i, f in enumerate(feats)]


class GatedLogitFusion(nn.Module):
    """
    ⭐ HỢP NHẤT MUỘN Ở MỨC LOGIT — bản SỬA LỖI của `GatedFusion`.

    ⚠️ VÌ SAO `GatedFusion` (nhân alpha vào ĐẶC TRƯNG) KHÔNG hoạt động:
    đo thực nghiệm trên YawDD cho alpha ra gần ĐỀU (full=0.321 face=0.331 eye=0.348)
    dù đã biết chắc luồng ngoại hình vô dụng. Lý do: sau cổng còn một MLP, nên khi
    alpha_full nhỏ đi MLP chỉ việc phóng to trọng số ở đúng các chiều đó — tích
    `alpha * W` giữ nguyên. Cổng bị TRIỆT TIÊU, không xác định được (non-identifiable),
    và gradient không có lý do gì đẩy alpha lệch khỏi điểm khởi tạo.

    CÁCH SỬA: cho MỖI LUỒNG tự sinh logit phân lớp, rồi alpha trộn các logit đó:
        logits = sum_i alpha_i * head_i(f_i)
    Giờ alpha KHÔNG thể bị hấp thụ vì phía sau không còn lớp học nào nữa. Một luồng
    cho logit rác BẮT BUỘC phải bị hạ alpha thì loss mới giảm -> alpha phản ánh đúng
    "mức độ tin cậy của từng luồng", đọc thẳng ra được thành kết quả nghiên cứu.

    `entropy_weight` > 0 thêm phạt entropy để cổng dứt khoát hơn (đẩy về one-hot)
    thay vì dàn đều cho an toàn.
    """

    def __init__(self, hiddens, num_classes, tau=1.0, entropy_weight=0.0):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(h, num_classes) for h in hiddens])
        self.logits_gate = nn.Parameter(torch.zeros(len(hiddens)))
        self.tau = tau
        self.entropy_weight = entropy_weight

    def alphas(self):
        return torch.softmax(self.logits_gate / self.tau, dim=0)

    def gate_penalty(self):
        """Phạt entropy của alpha — cộng vào loss để cổng dứt khoát. 0 nếu tắt."""
        if self.entropy_weight <= 0:
            return torch.zeros((), device=self.logits_gate.device)
        a = self.alphas()
        ent = -(a * torch.log(a + 1e-9)).sum()
        return self.entropy_weight * ent

    def forward(self, feats):
        a = self.alphas()
        stacked = torch.stack([h(f) for h, f in zip(self.heads, feats)], dim=0)
        return (a.view(-1, 1, 1) * stacked).sum(0), a


class GatedMultiStream(nn.Module):
    """
    Model đa luồng hoàn chỉnh: mỗi luồng một encoder -> ModalityDropout -> hợp nhất.

    `fusion_mode`:
      "logit"   (MẶC ĐỊNH, khuyến nghị) — `GatedLogitFusion`, alpha xác định được.
      "feature" — `GatedFusion` + MLP, giữ lại để ĐỐI CHỨNG cho thấy alpha bị triệt tiêu.

    `encoders` là list nn.Module, mỗi cái nhận đầu vào của luồng đó và trả (B, hidden_i).
    Dùng được với cả LSTMClassifier (chuỗi) lẫn MLP (vector thống kê).
    """

    def __init__(self, encoders, hiddens, num_classes,
                 mlp_hidden=64, dropout=0.5, modality_dropout=0.2, tau=1.0,
                 fusion_mode="logit", entropy_weight=0.0):
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self.mod_drop = ModalityDropout(modality_dropout)
        self.fusion_mode = fusion_mode
        if fusion_mode == "logit":
            self.gate = GatedLogitFusion(hiddens, num_classes, tau=tau,
                                         entropy_weight=entropy_weight)
            self.mlp = None
        else:
            self.gate = GatedFusion(len(encoders), tau=tau)
            self.mlp = nn.Sequential(
                nn.Linear(sum(hiddens), mlp_hidden), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(mlp_hidden, num_classes))
        self.last_alphas = None

    def gate_penalty(self):
        """Phạt entropy (chỉ có ở chế độ 'logit'). Cộng vào loss khi train."""
        if hasattr(self.gate, "gate_penalty"):
            return self.gate.gate_penalty()
        return torch.zeros((), device=next(self.parameters()).device)

    def forward(self, xs):
        feats = [enc(x) for enc, x in zip(self.encoders, xs)]
        feats = self.mod_drop(feats)
        fused, a = self.gate(feats)
        self.last_alphas = a.detach()
        return fused if self.mlp is None else self.mlp(fused)

    def alpha_report(self, stream_names=None):
        """Chuỗi mô tả alpha để in ra log / bảng báo cáo."""
        a = self.gate.alphas().detach().cpu().numpy()
        if stream_names is None:
            stream_names = [f"luồng{i}" for i in range(len(a))]
        return "  ".join(f"{n}={v:.3f}" for n, v in zip(stream_names, a))
