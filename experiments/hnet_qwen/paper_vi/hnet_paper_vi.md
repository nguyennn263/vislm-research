# Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (bản dịch tiếng Việt)

**Sukjun Hwang** (Carnegie Mellon University), **Brandon Wang** (Cartesia AI), **Albert Gu** (Carnegie Mellon University, Cartesia AI)

> **Nguồn:** arXiv:2507.07955v2 (15/07/2025), https://arxiv.org/abs/2507.07955 · Code: https://github.com/goombalab/hnet
> **Giấy phép:** bài gốc phát hành theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bản này là bản dịch (tác phẩm phái sinh), cũng theo CC BY 4.0.
> **Thay đổi so với bản gốc:** dịch sang tiếng Việt, giữ nguyên thuật ngữ kỹ thuật tiếng Anh; chuyển LaTeX sang Markdown (bỏ màu nền trong bảng/hình, trích dẫn ghi bằng cite key dạng [Key]). Hình lấy từ bản gốc. Danh sách tài liệu tham khảo: xem bản gốc.
> Nếu có chỗ nào nghĩa không rõ, bản tiếng Anh là bản chuẩn.

## Abstract (Tóm tắt)

Những tiến bộ lớn của các mô hình ngôn ngữ (language model, LM) trong những năm gần đây phần lớn đến từ việc chuyển dịch từ các mô hình chuyên biệt được thiết kế cho những tác vụ cụ thể sang các mô hình tổng quát dựa trên những kiến trúc mạnh (ví dụ Transformer) có khả năng học mọi thứ từ dữ liệu thô. Bất chấp xu hướng này, các bước tiền xử lý như tokenization vẫn là rào cản đối với những foundation model thực sự end-to-end. Chúng tôi giới thiệu một tập hợp các kỹ thuật mới cho phép xây dựng cơ chế **dynamic chunking** (phân đoạn động), tự động học các chiến lược phân đoạn phụ thuộc vào nội dung và ngữ cảnh, được học đồng thời với phần còn lại của mô hình. Đưa cơ chế này vào một **hierarchical network (H-Net)** (mạng phân cấp) tường minh cho phép thay thế pipeline tokenization–LM–detokenization (vốn phân cấp một cách ngầm định) bằng một mô hình duy nhất được học hoàn toàn end-to-end. Khi cân bằng về compute và dữ liệu, một H-Net với một stage phân cấp hoạt động ở mức byte vượt trội một Transformer language model mạnh hoạt động trên các token BPE. Lặp lại phân cấp thành nhiều stage còn tăng hiệu năng hơn nữa nhờ mô hình hóa nhiều mức trừu tượng, cho thấy khả năng scaling theo dữ liệu tốt hơn đáng kể và ngang bằng Transformer dựa trên token có kích thước gấp đôi. Các H-Net được pretrain trên tiếng Anh cho thấy độ robust (bền vững) ở mức ký tự tăng lên đáng kể, và về mặt định tính học được những chiến lược chunking có ý nghĩa, phụ thuộc vào dữ liệu mà không cần bất kỳ heuristic hay giám sát tường minh nào. Cuối cùng, mức cải thiện của H-Net so với các pipeline dùng tokenization còn lớn hơn nữa ở những ngôn ngữ và modality có heuristic tokenization yếu hơn, như tiếng Trung và code, hay chuỗi DNA (cải thiện gần $4\times$ về hiệu quả dữ liệu so với các baseline), cho thấy tiềm năng của những mô hình thực sự end-to-end, học và scale tốt hơn từ dữ liệu chưa qua xử lý.

## 1 Introduction (Giới thiệu)

Một mục tiêu rộng của deep learning là học các mẫu (pattern) có ý nghĩa từ dữ liệu thô, tự động trích xuất đặc trưng và xây dựng các trừu tượng theo cách end-to-end. Tuy nhiên, **tokenization** với từ vựng cố định — quá trình nén văn bản thô thành các chunk được định nghĩa sẵn thông qua những thuật toán như byte-pair encoding (BPE) [BPE; SentencePiece] — vẫn là một bước tiền xử lý thủ công phổ biến trong các mô hình ngôn ngữ (LM) hiện đại [Llama3; GPT3]. Tokenization đi kèm hàng loạt nhược điểm đã được ghi nhận rõ, từ khả năng hiểu ở mức ký tự kém, thiếu ý nghĩa và khả năng diễn giải, cho đến hiệu năng suy giảm trên các ngôn ngữ và modality phức tạp [petrov2023language; ahia2023all; belinkov2017synthetic; Adv-BERT; ByT5; Canine].[^1-1] Thay thế pipeline tokenization–LM–detokenization bằng một mô hình end-to-end duy nhất cũng sẽ phù hợp hơn với tinh thần của deep learning, lý tưởng là scale mạnh hơn theo dữ liệu và số tham số (x. *the bitter lesson*) [sutton2019bitter; peric2025bitter]. Tuy vậy, tokenization vẫn là một thành phần không thể thiếu của các mô hình ngôn ngữ và các loại dữ liệu tuần tự khác nhờ khả năng nén và rút ngắn chuỗi; cho đến nay, chưa có mô hình *end-to-end* không dùng tokenizer nào đạt được hiệu năng của các mô hình ngôn ngữ dựa trên tokenizer khi được cân bằng về ngân sách tính toán.

Một loạt công trình gần đây đã hướng tới việc vượt qua tokenization trong các mô hình chuỗi autoregressive, điều này đòi hỏi giải quyết một chuỗi thách thức kỹ thuật khó khăn:[^1-2]

- Mô hình hóa ngôn ngữ trực tiếp ở mức byte với các kiến trúc isotropic[^1-3] có thể được cải thiện bằng các mô hình chuỗi hiệu quả như MambaByte [MambaByte], nhưng vẫn chịu chi phí tính toán quá lớn trong khi kém hơn các mô hình dùng tokenization trong thiết lập cân bằng compute.
- Để cải thiện hiệu quả, các kiến trúc phân cấp như Hourglass Transformer [HourglassTransformer] và MegaByte [MegaByte] dùng các mô hình nhỏ ở mức byte để nén đầu vào thô thành các chuỗi được lấy mẫu thưa (subsampled), sau đó được xử lý bởi một mô hình ngôn ngữ tiêu chuẩn mạnh hơn. Tuy nhiên, các chiến lược pooling đơn giản như nén mỗi $k$ đầu vào không phụ thuộc vào dữ liệu, và hoạt động kém trên các modality có tốc độ thông tin thay đổi như ngôn ngữ.
- SpaceByte [SpaceByte] và Byte Latent Transformer [BLT] đưa ra các chiến lược chunking phụ thuộc dữ liệu, chẳng hạn các heuristic dựa trên ký tự phân cách (delimiter) hoặc dựa trên entropy. Tuy nhiên, các heuristic này dựa vào những bộ dự đoán boundary phụ trợ *bên ngoài*, do đó phụ thuộc vào modality và không hoàn toàn end-to-end.
- Mặc dù các bộ dự đoán boundary có thể huấn luyện đồng thời là giải pháp lý tưởng, chúng đòi hỏi tối ưu các phép chọn rời rạc mà không có giám sát, vốn về bản chất là một bài toán khó. Do đó, các cách tiếp cận end-to-end hiện có [DPT] gặp bất ổn định khi huấn luyện, khiến chúng không thể scale vượt quá các mô hình nhỏ hoặc lồng ghép các phân cấp nhiều mức.

Về bản chất, việc tạo ra một kiến trúc không dùng tokenizer đòi hỏi phải tích hợp trực tiếp quá trình chunking dữ liệu vào mô hình, đồng thời vượt qua các thách thức về hiệu quả, khả năng học (learnability) và độ ổn định ở quy mô lớn.

### Dynamic Chunking: End-to-end Sequence Modeling Without Tokenization (Dynamic Chunking: mô hình hóa chuỗi end-to-end không cần tokenization)

Trong công trình này, chúng tôi giới thiệu một **hierarchical network (H-Net)** end-to-end, nén dữ liệu thô thông qua một quá trình **dynamic chunking (DC)** đệ quy, phụ thuộc dữ liệu (Hình 1). H-Net đạt hiệu quả ngang với các pipeline dùng tokenization trong khi cải thiện đáng kể khả năng mô hình hóa, bằng cách thay thế các heuristic thủ công bằng phân đoạn nhận biết nội dung (content-aware) và phụ thuộc ngữ cảnh được học từ dữ liệu.

**Hierarchical Processing (Xử lý phân cấp).** H-Net áp dụng kiến trúc phân cấp từ các công trình trước [SaShiMi; HourglassTransformer; SpaceByte], tương tự một U-Net autoregressive [U-Net]: (i) dữ liệu thô được xử lý bởi một **encoder network** nhỏ, (ii) sau đó được downsample và đưa qua một **main network** hoạt động trên các chunk đã nén, (iii) và cuối cùng được upsample trước khi đưa qua một **decoder network** hoạt động ở độ phân giải gốc. Tính module này tạo ra một phân cấp xử lý tự nhiên, trong đó các stage bên ngoài nắm bắt các mẫu chi tiết (fine-grained) còn các stage bên trong hoạt động trên các biểu diễn thô (coarse) tương tự token truyền thống. Điều quan trọng là, trong khi main network chứa phần lớn tham số và có thể là bất kỳ kiến trúc tiêu chuẩn nào được thiết kế để hoạt động trên ngôn ngữ đã tokenize — như Transformer [Transformer] hay state space model (SSM) [Mamba] — chúng tôi chỉ ra rằng encoder network và decoder network được cải thiện mạnh khi dùng SSM, vốn có inductive bias thiên về nén [gu2025tradeoffs].

**Dynamic Chunking.** Cốt lõi của H-Net là một cơ chế dynamic chunking (DC) mới, đóng vai trò giao tiếp giữa main network và các encoder/decoder network, học cách phân đoạn dữ liệu trong khi vẫn dùng tối ưu khả vi (differentiable) tiêu chuẩn. DC gồm hai kỹ thuật mới bổ trợ cho nhau: (i) một **routing module** dự đoán boundary giữa các phần tử liền kề thông qua một điểm tương đồng (similarity score), (ii) và một **smoothing module** nội suy các biểu diễn dựa trên đầu ra của router, làm giảm ảnh hưởng của các boundary không chắc chắn và cải thiện đáng kể khả năng học. Bằng cách kết hợp các kỹ thuật này với một hàm loss phụ trợ mới nhắm tới tỉ lệ downsampling mong muốn, cùng các kỹ thuật hiện đại để học các lựa chọn rời rạc dựa trên gradient [MoE; STE], DC cho phép H-Net học cách nén dữ liệu theo cách hoàn toàn end-to-end.

**Signal Propagation (Lan truyền tín hiệu).** Chúng tôi giới thiệu một số kỹ thuật về kiến trúc và huấn luyện nhằm cải thiện độ ổn định và khả năng scale trong quá trình tối ưu end-to-end. Các kỹ thuật này bao gồm: (i) đặt các phép chiếu (projection) và các lớp chuẩn hóa (normalization) một cách cẩn thận để cân bằng lan truyền tín hiệu giữa các mạng con tương tác với nhau, và (ii) điều chỉnh các tham số tối ưu cho từng lớp dựa trên số chiều và effective batch size của lớp đó, vốn thay đổi giữa các stage của cấu trúc phân cấp.

Tổng hợp lại, H-Net học các chiến lược phân đoạn được *tối ưu đồng thời* với backbone chính, nén động các vector đầu vào thành những chunk có ý nghĩa dựa trên thông tin ngữ cảnh. H-Net là mô hình ngôn ngữ đầu tiên thực sự end-to-end và không dùng tokenizer: với một stage dynamic chunking duy nhất, **một *H-Net mức byte* đạt perplexity và hiệu năng downstream ngang một *Transformer mạnh dùng BPE tokenization*** ở các kích thước vượt quá 1B tham số. Về mặt thực nghiệm, module dynamic chunking tự nhiên nén dữ liệu về độ phân giải tương tự các BPE tokenizer (4.5-5 byte/chunk) và về mặt định tính học được các boundary có ý nghĩa, tất cả đều không cần bất kỳ giám sát hay heuristic bên ngoài nào.

![Hình 1](fig/main.png)

*Hình 1: **(trái)** Tổng quan kiến trúc H-Net với thiết kế phân cấp hai stage ($S=2$). **(phải)** Dynamic Chunking (DC). **(dưới-phải)** Các thành phần chính của một chunking layer: (a) một routing module để vạch boundary của chunk một cách động, và (b) một downsampler giữ lại có chọn lọc các vector dựa trên các chỉ báo boundary (boundary indicator), giảm độ dài chuỗi trong khi bảo toàn các vị trí quan trọng về ngữ nghĩa. **(trên-phải)** Các thành phần chính của một dechunking layer: (c) một smoothing module để chuyển các chunk rời rạc thành các biểu diễn được nội suy, và (d) một upsampler khôi phục các vector đã nén về độ phân giải gốc dựa trên các chỉ báo boundary. $\mathsf{Linear}$ trong Phương trình (3) và $\mathsf{STE}$ trong Phương trình (7) được lược bỏ trong hình minh họa cho ngắn gọn.*

### Hierarchical Chunking: From Data to Abstractions (Hierarchical Chunking: từ dữ liệu đến các trừu tượng)

Không chỉ giải quyết vấn đề tokenization, H-Net còn cải thiện mô hình hóa chuỗi nói chung trên nhiều thiết lập khác nhau. Subword tokenization trong các mô hình ngôn ngữ là một trường hợp đặc biệt của *chunking* — quá trình xây dựng các trừu tượng cấp cao hơn từ dữ liệu cấp thấp — và là một thành phần trung tâm của trí thông minh.[^1-4] Điều quan trọng là, vì H-Net hoàn toàn end-to-end, **nó có thể được lặp lại một cách đệ quy: bản thân main network có thể là một H-Net**. Một cách trực quan, càng nhiều stage chunking thì càng biểu diễn các ý nghĩa bậc cao hơn; giống như các ký tự có thể được ghép thành từ, các từ có thể được ghép thành mệnh đề, câu, và hơn thế nữa. Do đó, lặp lại phân cấp sẽ dẫn đến việc sử dụng compute và tham số hiệu quả hơn nữa, và suy luận hiệu quả hơn trên các biểu diễn đã nén.

Các H-Net đệ quy đại diện cho một lớp kiến trúc foundation model mới, không chỉ vượt qua tokenization mà còn khám phá và hoạt động trên các trừu tượng được học từ dữ liệu thô, dẫn đến các mô hình chất lượng cao hơn với ít tiền xử lý hơn. Lặp lại H-Net 1-stage thành 2 stage phân cấp cải thiện thêm năng lực của nó và vượt trội mạnh mẽ tất cả các baseline, với đường cong huấn luyện dốc hơn và scaling theo dữ liệu tốt hơn. Một H-Net 2-stage mức byte vượt qua perplexity của một Transformer mạnh dùng tokenization chỉ sau 30B byte huấn luyện, với khoảng cách ngày càng nới rộng trong suốt quá trình huấn luyện, và đạt kết quả đánh giá downstream ngang với Transformer dùng tokenization có kích thước gấp đôi.

Cuối cùng, H-Net hiện thực hóa các lợi ích của việc vượt qua tokenization:

- *Robustness (Độ bền vững)*. Không cần hỗn hợp dữ liệu đặc biệt, H-Net đã pretrain bền vững hơn đáng kể trước các nhiễu loạn văn bản so với Transformer dựa trên token, khi được đánh giá trên bộ benchmark HellaSwag có nhiễu (noisy HellaSwag).
- *Interpretability (Khả năng diễn giải)*. Các hình ảnh trực quan định tính về các boundary đã học cho thấy H-Net tự động khám phá ra các đơn vị nhất quán về ngữ nghĩa mà không cần giám sát tường minh, khẳng định rằng học end-to-end phát hiện thành công các mẫu cấu trúc vốn theo truyền thống được áp đặt thông qua tokenization thủ công.
- *Other languages (Các ngôn ngữ khác)*. Những cải thiện của H-Net còn rõ rệt hơn trên các ngôn ngữ không có tín hiệu phân đoạn hiển nhiên, bao gồm tiếng Trung và code ($59.9 \to 66.3$ trên XWinograd-zh so với Transformer dùng tokenization) và mô hình hóa ngôn ngữ DNA (hiệu quả dữ liệu cải thiện $3.6\times$ so với các mô hình isotropic).

Chúng tôi công bố công khai mã nguồn mô hình[^1-5] và các checkpoint đã pretrain[^1-6].

## 2 H-Net Architecture (Kiến trúc H-Net)

H-Net được định nghĩa là các mạng phân cấp giống U-Net, nhưng với *dynamic subsampling* (lấy mẫu thưa động) phụ thuộc dữ liệu được học end-to-end cùng với phần còn lại của mô hình. Trước tiên, chúng tôi giới thiệu kiến trúc phân cấp của H-Net cho xử lý nhiều mức, thiết lập các nguyên tắc thiết kế chính (Mục 2.1). Sau đó, chúng tôi trình bày cơ chế dynamic chunking học cách nén nhận biết nội dung thông qua tối ưu tiêu chuẩn (Mục 2.2). Tiếp theo, chúng tôi trình bày chi tiết các cải tiến về kiến trúc và tối ưu được thiết kế riêng cho mô hình hóa chuỗi phân cấp (Mục 2.3). Cuối cùng, chúng tôi giải thích cách H-Net bảo toàn tính chất autoregressive xuyên suốt cấu trúc phân cấp trong cả huấn luyện lẫn suy luận (Mục 2.4).

### 2.1 Architectural Overview (Tổng quan kiến trúc)

#### 2.1.1 Components of H-Net (Các thành phần của H-Net)

H-Net sử dụng một kiến trúc phân cấp gồm ba thành phần chính — các encoder network ($\mathcal{E}$), main network ($\mathcal{M}$) và các decoder network ($\mathcal{D}$) — trong đó mỗi thành phần được hiện thực bằng một chồng các lớp trộn chuỗi (sequence mixing layer) (ví dụ Transformer hoặc state space model). Ở dạng đơn giản nhất, một H-Net một stage gồm một encoder network, một main network và một decoder network. Điều cốt yếu là đặc điểm then chốt của kiến trúc nằm ở tính chất độc đáo của main network: bản thân nó có thể được khởi tạo thành một H-Net hoàn chỉnh, cho phép xây dựng đệ quy các phân cấp nhiều mức.

Thiết kế đệ quy này cho phép H-Net scale tới độ sâu tùy ý. Trong một mô hình $S$ stage, chúng tôi ký hiệu các thành phần ở mỗi stage bằng chỉ số trên: encoder network là $\mathcal{E}^s$ và decoder network là $\mathcal{D}^s$ với các stage $0 \leq s < S$, còn main network $\mathcal{M}$ chỉ nằm ở stage cuối cùng $s=S$. Ví dụ, một mô hình hai stage chứa $\mathcal{E}^0$, $\mathcal{E}^1$, $\mathcal{M}$, $\mathcal{D}^1$ và $\mathcal{D}^0$, như minh họa trong Hình 1-(trái). Xuyên suốt bài báo này, chúng tôi dùng chỉ số trên để ký hiệu chỉ số stage, nhưng lược bỏ chúng khi tất cả các biến trong một phương trình thuộc cùng một stage.

Lấy cảm hứng từ kiến trúc U-Net [U-Net], H-Net nén dần các chuỗi đầu vào thành ít vector hơn với các embedding giàu ngữ nghĩa hơn thông qua một chunking layer, xử lý các biểu diễn này trong main network, rồi giải nén chuỗi trở lại độ phân giải gốc bằng một dechunking layer. Tuy nhiên, khác với các thiết kế U-Net truyền thống, H-Net xác định các boundary chunking một cách động thay vì dùng các phép pooling kích thước cố định. Toàn bộ pipeline có thể được hình thức hóa như sau:

$$
\hat{x}^{s} = \mathcal{E}^{s}(x^{s}), \qquad\qquad \hat{z}^S = \mathcal{M}(x^S), \qquad\qquad \hat{z}^{s} = \mathcal{D}^{s}(z^{s}), \tag{1}
$$

trong đó các phép toán của chunking layer và dechunking layer được định nghĩa là:

$$
(x^{s+1}, p^{s}) = \mathsf{Chunk}(\hat{x}^s), \tag{2}
$$

$$
z^{s} = \mathsf{Dechunk}(\hat{z}^{s+1}, p^{s}) + \mathsf{Linear}(\hat{x}^{s}). \tag{3}
$$

Đầu vào ban đầu của mô hình là $x^0 \in \mathbb{R}^{L^0 \times D^0}$, trong đó $L^0$ là độ dài chuỗi đầu vào và $D^0$ là số chiều embedding. Một cách trực quan, $p^{s} \in [0,1]^{L^s}$ biểu diễn độ tin cậy của router chunking rằng token đó nên được chuyển vào stage chính.[^1-7] Giá trị này thiết yếu cho cả phép chunk (Mục 2.2.1) và phép dechunk (Mục 2.2.2).

#### 2.1.2 Design Principles (Các nguyên tắc thiết kế)

**Encoder and Decoder Networks (Encoder network và decoder network).** Encoder network và decoder network trong H-Net phải đối mặt với những ràng buộc thiết kế đặc thù do mục tiêu kép và yêu cầu tính toán của chúng. Mỗi encoder phải đồng thời (i) bảo toàn thông tin chi tiết để truyền tới decoder tương ứng thông qua các kết nối residual (3), và (ii) nén đầu vào thành các chunk có biểu diễn phong phú hơn cho main network. Đến lượt mình, decoder phải kết hợp hiệu quả các biểu diễn thô từ main network với các chi tiết tinh từ residual của encoder.

Quan trọng là, cả encoder lẫn decoder đều hoạt động trên các chuỗi chưa nén, khiến hiệu quả tính toán trở thành một ràng buộc thiết kế đáng kể, định hình các lựa chọn kiến trúc của chúng tôi. Các nghiên cứu gần đây cho thấy state space model (SSM) [S4; Mamba] vượt trội trong xử lý dữ liệu chi tiết, bao gồm âm thanh [SaShiMi], chuỗi DNA [Caduceus] và tín hiệu điều khiển robot [ssm-rl].

Dựa trên những nhận định này, chúng tôi dùng các lớp Mamba-2 [Mamba2] làm khối xây dựng chính cho encoder network và decoder network. Lựa chọn này mang lại hai lợi ích đáng kể: xử lý hiệu quả các đầu vào chi tiết, và hiệu quả được cải thiện đáng kể khi xử lý các chuỗi dài chưa nén. Các nghiên cứu ablation của chúng tôi (Mục 3.3) xác nhận rằng các encoder/decoder dựa trên SSM vượt trội đáng kể so với các lớp Transformer, không chỉ ở mức byte mà cả trên các đầu vào thô hơn, điều mà chúng tôi cho là nhờ inductive bias thiên về nén mạnh hơn của chúng, giúp xây dựng các trừu tượng [gu2025tradeoffs].

**Main Network.** Hiệu quả tính toán của H-Net bắt nguồn từ việc phân bổ tham số có chiến lược. Chúng tôi tập trung phần lớn năng lực của mô hình vào main network, vốn hoạt động trên các chuỗi được nén dần. Sau $S$ stage nén, main network nhận các chuỗi với $L^S \ll L^0$, cho phép dùng các mạng lớn hơn nhiều trong cùng ngân sách tính toán. Thiết kế này phản ánh hai nguyên tắc chính: (i) các chuỗi đã nén cho phép dùng nhiều tham số và compute hơn trên mỗi chunk, và (ii) các trừu tượng cấp cao hơn được hưởng lợi từ năng lực xử lý lớn hơn.

Main network hoạt động như một mô hình ngôn ngữ tiêu chuẩn và có thể dùng bất kỳ kiến trúc trộn chuỗi nào. Chúng tôi mặc định dùng các lớp Transformer vì hai lý do: các biểu diễn đã nén phù hợp tốt với thế mạnh của Transformer trong việc xử lý các token rời rạc, giàu ngữ nghĩa, và lựa chọn này cho phép so sánh có kiểm soát hơn với các baseline Transformer dựa trên BPE truyền thống trong các thí nghiệm của chúng tôi. Tuy nhiên, thiết kế module cũng cho phép thay thế dễ dàng bằng các kiến trúc khác (ví dụ một state space model, mô hình hybrid, hoặc chính H-Net) như được khảo sát trong các ablation của chúng tôi.

**Architectural Guidelines (Các hướng dẫn kiến trúc).** So với các mô hình isotropic tiêu chuẩn, cấu trúc của H-Net đưa vào một số chiều tham số kiến trúc mới để cân bằng việc phân bổ tham số/compute cho từng mạng. Để đơn giản hóa không gian tìm kiếm, chúng tôi tuân theo một vài hướng dẫn chung.

- Thứ nhất, chúng tôi đảm bảo độ rộng mô hình (thường được gọi là $d_{\text{model}}$ đối với các kiến trúc isotropic) đơn điệu theo phân cấp: $D^0 \leq D^1 \leq \dots \leq D^S$. Điều này cho phép tăng compute và tham số dùng trong main network mà không cần tăng đáng kể độ sâu của nó.
- Thứ hai, việc dùng các lớp SSM hiệu quả và mạnh ở các mạng bên ngoài cho phép giảm số lớp so với các kiến trúc tương tự trước đây vốn chỉ dùng lớp Transformer [SpaceByte]; trong bài báo này, chúng tôi luôn giữ bốn lớp (hoặc tương đương bốn lớp Mamba) trong mỗi encoder/decoder network.

Để xử lý sự thay đổi số chiều mà không cần thêm một lớp linear, chúng tôi áp dụng kỹ thuật dùng trong SpaceByte [SpaceByte] với một thay đổi nhỏ: để mở rộng số chiều (tức là $D^{s} \rightarrow D^{s+1}$), chúng tôi nối vào mọi vector một vector dùng chung có thể huấn luyện với số chiều $D^{s+1}-D^{s}$; để giảm số chiều (tức là $D^{s+1} \rightarrow D^{s}$), chúng tôi lấy $D^{s}$ chiều đầu tiên của mỗi vector.

Chúng tôi lưu ý rằng hiệu năng của H-Net nhiều khả năng còn có thể được cải thiện bằng cách tinh chỉnh cẩn thận hơn việc phân bổ lớp và các hyperparameter giữa các mạng con.

### 2.2 Dynamic Chunking (DC)

H-Net học các boundary chunking thông qua huấn luyện end-to-end, cho phép nó xác định một cách thích ứng các đơn vị có ý nghĩa ngữ nghĩa. Hơn nữa, cách tiếp cận động này cho phép mô hình phân bổ tài nguyên tính toán hiệu quả bằng cách nén các vùng ít thông tin trong khi bảo toàn nội dung giàu thông tin ở độ chi tiết phù hợp.

#### 2.2.1 Chunking Layer

Chunking layer ($\mathsf{Chunk}$ trong Phương trình (2)) gồm một routing module và một downsampler, như minh họa trong Hình 1-(dưới-phải).

**Routing Module.** Trong dữ liệu tự nhiên, các boundary có ý nghĩa có xu hướng xuất hiện tại những điểm chuyển đổi về ngữ cảnh hoặc ngữ nghĩa. Từ quan sát này, chúng tôi bổ sung một inductive bias bằng cách đo độ tương đồng giữa các biểu diễn liền kề: khi ngữ cảnh thay đổi, các vector liên tiếp nên có độ tương đồng thấp hơn. Routing module hiện thực trực giác này thông qua cosine similarity giữa các đầu ra liền kề của encoder. Với đầu ra encoder $\hat{X}$, nó tính xác suất boundary $p_t$ và chỉ báo boundary $b_t$ như sau:

$$
q_t = W_q \hat{x}_t, \quad k_t = W_k \hat{x}_t, \qquad p_t = \frac{1}{2} \left(1 - \frac{q_t^\top k_{t-1}}{\left\Vert q_t \right\Vert \left\Vert k_{t-1} \right\Vert}\right) \in [0, 1], \quad b_t = \mathbf{1}_{\{p_t \geq 0.5\}}, \tag{4}
$$

trong đó theo định nghĩa $p_1 = 1.0$, đảm bảo chuỗi bắt đầu bằng một boundary. Công thức này chuyển cosine similarity thành một điểm boundary hay xác suất boundary: lý tưởng là, khi các vector liên tiếp $\hat{x}_{t-1}$ và $\hat{x}_t$ nằm hai bên một boundary ngữ nghĩa (ví dụ giữa các hình vị, từ hoặc cụm từ), các phép chiếu $q_t$ và $k_{t-1}$ của chúng phân kỳ trong không gian ẩn (latent space), cho cosine similarity thấp và do đó xác suất boundary $p_t$ cao.

**Downsampler.** Downsampler nén các đầu ra encoder $\hat{x}^s$ thành một tập vector rút gọn $x^{s+1}$ dựa trên các chỉ báo boundary $\{b_t^s\}_{t=1}^{L^s}$. Trong số các chiến lược nén khả dĩ — bao gồm mean pooling, max pooling hoặc cross-attention — chúng tôi chọn cách chọn trực tiếp các vector được đánh dấu boundary vì tính đơn giản và hiệu quả của nó (xem Phụ lục E.1 cho các ablation).

Như minh họa trong Hình 1-(b), cách tiếp cận này tuân theo một quy tắc chọn đơn giản: các vector có $b_t = 1$ được giữ lại trong chuỗi nén $x^{s+1}$, còn những vector có $b_t = 0$ bị loại bỏ. Tương tự, cùng downsampler đó cũng được áp dụng cho xác suất boundary, nén $p^s$ thành $P^{s+1}$ để dùng trong dechunking layer (xem Mục 2.2.2).

#### 2.2.2 Dechunking

Dechunking layer ($\mathsf{Dechunk}$ trong Phương trình (3)) gồm một smoothing module và một upsampler, như minh họa trong Hình 1-(trên-phải).

**Smoothing Module.** Thách thức then chốt trong việc huấn luyện một module dynamic chunking nằm ở bản chất rời rạc của các boundary chunk, vốn cản trở dòng gradient trong quá trình backpropagation. Chúng tôi giới thiệu smoothing module như một kỹ thuật để giải quyết vấn đề này. Như minh họa trong Hình 1-(c), thành phần này biến các phép chunking rời rạc thành các phép tính khả vi bằng cách tạo ra các phép nội suy mượt giữa các chunk. Cụ thể, smoothing module áp dụng một trung bình động lũy thừa (exponential moving average, EMA) với định nghĩa sau:

$$
\bar{z}_t = P_t \hat{z}_t + (1-P_t) \bar{z}_{t-1}. \tag{5}
$$

![Hình 2](fig/new_product.png)

*Hình 2: So sánh các chiến lược giải nén trên chuỗi ví dụ `"...new product!"`. ● biểu thị một boundary có độ tin cậy cao ($P_t=1.0$) và ◐ biểu thị một boundary có độ tin cậy thấp ($P_t=0.5$). Vì mỗi chữ cái trong ví dụ là duy nhất, chúng tôi dùng các chữ cái ở chỉ số dưới để biểu thị ngữ nghĩa kỳ vọng của các chunk. (a) Chunking tối ưu với các boundary oracle xác định các đơn vị có ý nghĩa về mặt ngôn ngữ học. (b) Chunking không tối ưu khi không có smoothing module. Điều này gây ra lệch căn chỉnh (misalignment) trong quá trình upsampling, khiến thông tin từ những ngữ cảnh sai bị lan truyền. (c) Giải nén được cải thiện với smoothing module, trong đó các chunk có độ tin cậy thấp được nội suy bằng tổ hợp có trọng số của các chunk trước đó, sửa lại các vùng được tô bóng. Trong các panel (b) và (c), chúng tôi diễn giải rằng các boundary có độ tin cậy thấp khiến encoder network embed các ngữ cảnh rộng hơn tại các vị trí tiếp theo. Cụ thể, các vector tại `_` và `!` lần lượt mã hóa `new_` và `duct!` (thay vì `w_` và `ct!`).*

Smoothing module của chúng tôi đảm nhận một số vai trò:

- **Differentiable boundary learning (Học boundary khả vi):** Nó biến phép upsampling rời rạc thành một phép liên tục, cho phép backpropagation hiệu quả qua các boundary chunk trong quá trình huấn luyện mà không cần các cách tiếp cận dựa trên khám phá ngẫu nhiên (stochastic exploration) [GumbelSoftmax].
- **Adaptive error correction (Sửa lỗi thích ứng):** Các chunk có độ tin cậy cao ($P_t \approx 1.0$) giữ nguyên boundary rời rạc ($\bar{z}_t \approx z_t$), trong khi các chunk có độ tin cậy thấp ($P_t \approx 0.5$) được làm mượt bằng thông tin từ các chunk trước đó, tạo thành một cơ chế tự sửa lỗi.
- **Training stability (Ổn định huấn luyện):** Bằng cách nội suy mượt giữa các lựa chọn rời rạc dựa trên điểm tin cậy, smoothing module ngăn mô hình overfit vào các mẫu chunking không tối ưu ở giai đoạn đầu huấn luyện.

Hình 2 minh họa điều này với ví dụ `"...new product!"`. Từ "product" có thể được phân tách về mặt hình thái học thành "pro-" và "-duct"[^1-8]. Không có smoothing module (xem Hình 2-(b)), chunking không tối ưu (ví dụ `"du"` như được thể hiện bằng các hình tròn tô một nửa) tạo ra sự lệch căn chỉnh làm gián đoạn dòng thông tin. Với smoothing module (xem Hình 2-(c)), các chunk có độ tin cậy thấp được làm mượt với ngữ cảnh trước đó, đảm bảo thông tin được lan truyền đúng và cho phép mô hình học các boundary chunk tối ưu thông qua gradient descent.

**Upsampler.** Chúng tôi thiết kế cẩn thận upsampler (xem Hình 1-(d)) để giải nén $\bar{z}^{s+1}$ cho khớp với độ phân giải gốc của đầu vào ở stage trước đó $z^{s}$, với định nghĩa sau:

$$
\begin{aligned}
c_t &= p_t^{b_t} (1-p_t)^{1-b_t}
= \begin{cases}
    p_t & \text{if } b_t=1,\\
    1 - p_t & \text{otherwise},
\end{cases}\\
\mathsf{STE}(c_t) &= c_t + \text{stopgradient}(1-c_t),
\end{aligned} \tag{6}
$$

$$
\begin{aligned}
\tilde{z}_t &= \bar{z}_{\sum_{k=1}^t b_k},\\
\mathsf{Upsampler}(\bar{z}, c)_t &= \mathsf{STE}\left(c_t\right) \cdot \tilde{z}_t.
\end{aligned} \tag{7}
$$

Mỗi thành phần phục vụ một mục đích cụ thể trong việc cho phép học end-to-end ổn định:

- **Confidence scoring (Chấm điểm độ tin cậy)** (6): Hệ số $c$ định lượng độ tin cậy của routing module vào các quyết định boundary của nó. Với các vị trí được đánh dấu là boundary ($b_t=1$), $c_t=p_t$ thưởng cho xác suất boundary cao. Ngược lại, với các vị trí không phải boundary ($b_t=0$), $c_t=1-p_t$ phạt các dự đoán boundary sai. Công thức này khuyến khích mô hình tạo ra xác suất boundary gần $1.0$ tại các boundary thực và gần $0.0$ ở những vị trí khác.
- **Gradient stabilization (Ổn định gradient)** (6): Straight-Through Estimator (STE) [STE] là một kỹ thuật đã được khẳng định từ lĩnh vực học biểu diễn rời rạc [VQ-VAE; GumbelSoftmax], làm tròn điểm tin cậy thành $1.0$ trong forward pass trong khi vẫn duy trì gradient liên tục trong backpropagation. Mặc dù H-Net đã cho hiệu năng mạnh mà không cần STE, việc bổ sung kỹ thuật này mang lại thêm một mức tăng hiệu năng, và về mặt thực nghiệm giúp ổn định hơn nữa động lực tối ưu.
- **Causal expansion (Mở rộng nhân quả)** (7): Phép upsampling lặp lại mỗi vector đã nén cho đến vị trí boundary tiếp theo, đảm bảo mỗi vị trí được tái tạo nhận thông tin từ chunk gần nhất của nó. Điều này duy trì dòng thông tin tuần tự trong khi mở rộng biểu diễn đã nén trở lại độ dài ban đầu.
- **Confidence-weighted decompression (Giải nén có trọng số theo độ tin cậy)** (7): Nhân các vector đã upsample với điểm tin cậy của chúng khuyến khích routing module đưa ra các quyết định chắc chắn và chính xác. Các boundary có độ tin cậy cao tạo ra tín hiệu thưởng trực tiếp, khuyến khích mô hình làm sắc nét các dự đoán boundary của nó thông qua phản hồi gradient.

#### 2.2.3 Ratio Loss

Nếu không có regularization tường minh, mô hình có thể hội tụ về các nghiệm tầm thường: hoặc giữ lại gần như toàn bộ vector (triệt tiêu lợi ích tính toán) hoặc nén quá mức (mất thông tin quan trọng). Lấy cảm hứng từ các cơ chế cân bằng tải (load balancing) trong các mô hình Mixture-of-Experts (MoE) [MoE], vốn đối mặt với thách thức tương tự trong việc duy trì mức sử dụng expert cân bằng, chúng tôi giới thiệu một ratio loss để định hướng việc nén:

$$
\mathcal{L}_\text{ratio} = \frac{N}{N-1} \left( (N-1) FG + (1-F) (1-G) \right), \qquad F = \frac{1}{L}\sum_{t=1}^{L} b_t, \quad G = \frac{1}{L}\sum_{t=1}^{L} p_t, \tag{8}
$$

trong đó $F$ biểu diễn tỉ lệ vector thực sự được chọn, $G$ là xác suất boundary trung bình, và $N$ điều khiển tỉ lệ nén mục tiêu. Về mặt cơ chế, mặc dù $F$ không khả vi, mạng vẫn có thể được huấn luyện hướng tới tỉ lệ nén mục tiêu thông qua $G$, vốn cung cấp phản hồi liên tục.

Khi $F = G$, loss đạt giá trị nhỏ nhất $\mathcal{L}_\text{ratio}=1$ khi $F = G = \frac{1}{N}$. Điều thú vị là về lý thuyết loss có thể xuống dưới $1$ khi $F \neq G$ (ví dụ $F = \frac{1}{N} + \epsilon$ và $G = \frac{1}{N} - \epsilon$), và chúng tôi thực sự quan sát thấy điều này trong quá trình huấn luyện. Bất chấp khả năng lý thuyết này, trên thực tế loss vẫn định hướng hiệu quả mô hình về tỉ lệ nén mong muốn. Trên thực tế, vì thiết kế kiến trúc của chúng tôi khuyến khích routing module đưa ra các quyết định chắc chắn (tức là xác suất boundary tiến về $0$ hoặc $1$), $F$ tự nhiên hội tụ về $G$, và loss định hướng hiệu quả mô hình về tỉ lệ nén mong muốn.

Kết hợp cùng loss dự đoán autoregressive (tức là $\mathcal{L} = \mathcal{L}_\text{AR} + \alpha \sum_{s=0}^{S-1} \mathcal{L}_\text{ratio}^{s}$), cơ chế này bảo toàn khả năng nén thích ứng theo nội dung: mô hình học được nên giữ lại vector nào dựa trên tầm quan trọng ngữ nghĩa thay vì tuân theo các mẫu định sẵn, điều phân biệt H-Net với các sơ đồ nén cố định. Chúng tôi cố định $\alpha = 0.03$ trong tất cả các thí nghiệm của bài báo này vì giá trị này mang lại sự cân bằng tốt giữa độ chính xác dự đoán và hiệu quả chunking; tuy nhiên, trong các thiết lập khác, có thể cần chọn hyperparameter này cẩn thận hơn.

Về mặt ký hiệu, đôi khi chúng tôi dùng $(N^0, N^1, \dots, N^s)$-DC để chỉ toàn bộ cơ chế dynamic chunking cùng với các tỉ lệ chunking mục tiêu của nó.

### 2.3 Improved Techniques for Hierarchical Sequence Modeling (Các kỹ thuật cải tiến cho mô hình hóa chuỗi phân cấp)

Chúng tôi giới thiệu một số kỹ thuật cải thiện kiến trúc tổng thể. Nhìn chung, có thể coi đây là các kỹ thuật cải thiện *lan truyền tín hiệu* (signal propagation) xuyên suốt mạng, giúp cải thiện độ ổn định và khả năng học.

**Norm Balance (Cân bằng norm).** Các mô hình ngôn ngữ lớn hiện đại dùng kiến trúc pre-normalization [GPT2; Llama], khác với thiết kế post-normalization của Transformer gốc [Transformer]. Theo các thực hành tốt đã được thiết lập, những mô hình này thường có một lớp normalization cuối cùng sau tất cả các residual block. H-Net áp dụng quy ước này thông qua *network normalization*, bằng cách đặt một RMSNorm [RMSNorm] ở cuối mỗi thành phần mạng ($\mathcal{E}^s$, $\mathcal{D}^s$ và $\mathcal{M}$).

Việc bổ sung lớp normalization này giải quyết một thách thức then chốt trong các kiến trúc phân cấp. Pre-normalization cho phép độ lớn của residual stream tăng không giới hạn qua các lớp liên tiếp, với norm của đặc trưng tăng đơn điệu. Với H-Net, điều này gây ra một vấn đề đặc biệt: kiến trúc tận dụng các kết nối residual để bảo toàn thông tin chi tiết qua các stage. Nếu không có network normalization, đầu ra từ các thành phần sâu hơn (đặc biệt là main network có nhiều lớp) sẽ lấn át tín hiệu residual từ các encoder network trước đó do norm đặc trưng mất cân bằng, bỏ qua các chi tiết tinh vốn thiết yếu cho việc giải nén. Các lớp normalization khôi phục sự cân bằng giữa đặc trưng đã xử lý và thông tin residual, đảm bảo cả hai đều đóng góp có ý nghĩa vào biểu diễn cuối cùng.

**Separation of Two Streams (Tách biệt hai luồng).** Đầu ra encoder ($\hat{x}$) phục vụ hai mục đích trong kiến trúc của chúng tôi: truyền thông tin chi tiết tới các decoder tương ứng thông qua kết nối residual, và cung cấp biểu diễn đã nén làm đầu vào cho các stage tiếp theo. Chức năng kép này tạo ra một thách thức thiết kế, vì hai vai trò này có thể được hưởng lợi từ những biểu diễn khác nhau. Chúng tôi xem xét ba phương án để giải quyết vấn đề này: (i) chỉ áp dụng một phép chiếu cho kết nối residual, (ii) chỉ áp dụng một phép chiếu cho đầu vào của main network, (iii) và áp dụng phép chiếu cho cả hai đường.

Như được chỉ ra trong Phương trình (3), chúng tôi chọn cách tiếp cận thứ nhất — chỉ thêm một phép chiếu ($\mathsf{Linear}$) vào kết nối residual. Lựa chọn này xuất phát từ nguyên tắc cơ bản trong thiết kế các mô hình deep learning [ResNet]: duy trì dòng gradient nguyên vẹn qua đường tính toán chính là yếu tố then chốt để huấn luyện hiệu quả.

Về mặt thực nghiệm, chúng tôi nhận thấy phương án thứ ba hoạt động kém hơn mặc dù có thêm tham số và tính toán, vì các phép chiếu bổ sung cản trở lan truyền gradient. Phương án thứ hai, dù bảo toàn gradient residual, lại làm gián đoạn dòng gradient của main network và có động lực huấn luyện kém hơn. Thiết kế được chọn của chúng tôi duy trì gradient không bị cản trở từ các stage sâu hơn trong khi cho phép kết nối residual điều chỉnh mức đóng góp của nó thông qua phép chiếu được học. Điều này khuyến khích mô hình tận dụng độ sâu tính toán của main network trong khi dùng residual với vai trò bổ trợ.

Một chi tiết bổ sung là kết nối residual này được khởi tạo gần 0; các phiên bản H-Net trước đây cho thấy đây là một chi tiết quan trọng, nhưng nó có thể ít quan trọng hơn khi kết hợp với các kỹ thuật bổ sung như LR modulation.

**Learning Rate Modulation (Điều biến learning rate).** Thiết kế phân cấp của H-Net đòi hỏi điều chỉnh cẩn thận learning rate giữa các stage để đảm bảo động lực huấn luyện cân bằng. Lý thuyết hiện đại khẳng định rằng các hyperparameter của mạng nơ-ron nên được scale theo những cách có thể dự đoán để đạt khả năng huấn luyện tối ưu [yang2020feature]. Cụ thể, các stage bên ngoài, vốn xử lý các chuỗi đầu vào dài hơn đáng kể, nhận learning rate cao hơn tương ứng so với các stage bên trong hoạt động trên biểu diễn đã nén. Việc scale này tuân theo các nguyên tắc đã được thiết lập, rằng learning rate được điều chỉnh dựa trên effective batch size và số chiều của mô hình. Hệ số scale cụ thể mà chúng tôi dùng tính đến cả tổng số đầu vào được xử lý ở mỗi stage và số chiều hidden tương ứng (xem Phụ lục C).[^1-9] Với cơ chế điều biến này, mô hình đạt được động lực huấn luyện ổn định hơn và khả năng hội tụ tốt hơn trên toàn bộ phân cấp. Đặc biệt, chúng tôi nhận thấy về mặt thực nghiệm rằng vì các stage bên ngoài ảnh hưởng trực tiếp tới các boundary chunk mà các stage bên trong phụ thuộc vào, learning rate cao hơn ở các stage bên ngoài dường như giúp tăng tốc việc học cơ chế chunking.

### 2.4 Autoregressive Training and Inference (Huấn luyện và suy luận autoregressive)

Mọi thành phần của H-Net (tức là encoder network, decoder network, main network và cơ chế dynamic chunking) đều được thiết kế cẩn thận để bảo toàn các tính chất autoregressive thiết yếu cho mô hình hóa ngôn ngữ.

**Training (Huấn luyện).** Trong quá trình huấn luyện, H-Net dùng causal masking tiêu chuẩn trên tất cả các lớp trộn chuỗi. DC duy trì tính nhân quả (causality) bằng cách tính xác suất boundary chỉ dựa trên các biểu diễn hiện tại và trước đó. Cụ thể, xác suất boundary $p_t$ phụ thuộc vào $q_t$ và $k_t$ từ vị trí hiện tại và vị trí trước đó (Phương trình (4)), đảm bảo không có rò rỉ thông tin từ các token tương lai. Smoothing module cũng duy trì tính nhân quả tương tự thông qua công thức đệ quy của nó (Phương trình (5)), trong đó mỗi đầu ra chỉ phụ thuộc vào các biểu diễn đã nén trong quá khứ.

**Inference (Suy luận).** Khi suy luận, H-Net sinh các byte thô (hoặc bất kỳ modality ngoài cùng nào) theo cách autoregressive với một quy trình được điều chỉnh để xử lý cấu trúc phân cấp của nó.

Việc sinh với một prompt diễn ra như sau:

1. **Initial processing (Xử lý ban đầu):** Trong giai đoạn prefill, chúng tôi tạo các chunk thông qua các encoder (như khi huấn luyện). Với mỗi thành phần (tức là các thành phần isotropic, routing module và dechunking layer), chúng tôi tạo ra một state. State của các thành phần isotropic (ví dụ KV cache cho các lớp Transformer, SSM state cho các lớp Mamba-2) được tạo như thông thường.
2. **DC state and DC step (State của DC và bước DC):** Như đã nêu ở trên, các module DC có công thức đệ quy giúp duy trì tính nhân quả khi huấn luyện. Các công thức đệ quy này trở thành các công thức autoregressive khi suy luận.
    1. **Routing Module:** Để tính $p_t$, chúng tôi cần $k_{t-1}$ (xem Phương trình (4)), vì vậy state gồm giá trị key của token được xử lý gần nhất.
    2. **Dechunking Layer:** Để tính $\tilde z_t$, chúng tôi cần $P_t$ và $\tilde z_{t-1}$. Do đó, state của dechunking layer nên gồm giá trị $\tilde z$ cuối cùng.
3. **Token Generation (Sinh token):**[^1-10] Để thực hiện một bước của mô hình, chúng tôi làm như sau đối với phân cấp 1-stage:
    1. Đưa token qua encoder network,
    2. Thực hiện một bước của routing module để xác định token có cần được main network xử lý hay không,
    3. Thực hiện một bước của main network nếu cần, trong trường hợp đó chúng tôi cũng cần thực hiện một bước của dechunking layer.
    4. Dùng kết quả của dechunking layer để thực hiện một bước của decoder network.

Một hệ quả của công thức suy luận này là, khi suy luận, H-Net quyết định riêng cho từng token lượng compute cần dùng để xử lý token đó. Do đó, H-Net có thể phân bổ nhiều hơn hoặc ít hơn compute cho các token khác nhau tùy theo mức nó cho là cần thiết. Một liên hệ đáng chú ý là quá trình suy luận này giống speculative decoding [SpeculativeDecoding; SpeculativeSampling], vốn cũng gồm một mạng nhỏ (*draft model*) chạy một bước trên mọi token, và một mạng lớn hơn (*verification model*) chỉ chạy một bước trên các chunk liền kề gồm vài token một.

[^1-1]: Nhiều trường hợp biên khác đã được thảo luận trong các trao đổi trực tuyến không chính thức thay vì trong các bài báo; chúng tôi xin dẫn các [bài giảng](https://x.com/karpathy/status/1657949234535211009) và [tweet](https://x.com/karpathy/status/1759996551378940395) của Andrej Karpathy.

[^1-2]: Phần related work mở rộng có thể được tìm thấy trong Phụ lục A, được tóm tắt trong Bảng 5.

[^1-3]: Các mô hình không phân cấp gồm các khối lặp lại, như Transformer tiêu chuẩn [Transformer].

[^1-4]: [Chunking](https://en.wikipedia.org/wiki/Chunking_(psychology)) là một khái niệm chính thức trong tâm lý học nhận thức, đóng vai trò trung tâm đối với trí nhớ và nhận thức của con người, và là nguồn cảm hứng cho thuật ngữ của công trình này.

[^1-5]: <https://github.com/goombalab/hnet>

[^1-6]: <https://huggingface.co/cartesia-ai>

[^1-7]: Đôi khi chúng tôi cũng gọi nó là một *xác suất* — nó được diễn giải như vậy trong Phụ lục F — mặc dù chúng tôi không dùng nó như một xác suất theo nghĩa hình thức.

[^1-8]: **pro-** — nghĩa là *về phía trước* (*forward* hoặc *forth*), **-duct** — từ tiếng Latin *ducere*, nghĩa là *dẫn dắt* hoặc *mang đến* (*to lead* hoặc *to bring*).

[^1-9]: Sau này chúng tôi nhận ra rằng SpaceByte cũng đã tuân theo cách scale LR của muP [yang2020feature] để tính đến số chiều mô hình $D^s$ [SpaceByte, Appendix B.2] (nhưng không tính đến việc scale theo batch size như chúng tôi). Bản hiện thực lại của chúng tôi không làm điều này và do đó không hoàn toàn trung thành với SpaceByte gốc.

[^1-10]: Ở đây, chúng tôi dùng từ *token* theo nghĩa sinh autoregressive, chỉ một bước thời gian, chứ không phải theo nghĩa đen là token BPE.


## 3 Experiments (Thí nghiệm)

*Bảng 1: **Kiến trúc của các mô hình ngôn ngữ chính, tất cả đều được khớp về dữ liệu/FLOP (data-/FLOP-matched).** $\mathcal{E}^0,\mathcal{D}^0$; $\mathcal{E}^1,\mathcal{D}^1$; $\mathcal{M}$ (trong bảng gốc, ba nhóm này được phân biệt bằng màu nền). T và M lần lượt ký hiệu một layer <u>T</u>ransformer và một layer <u>M</u>amba-2. Với các mô hình phân cấp ở mức byte, cột Tokenizer liệt kê cơ chế chunking. Các con số đứng trước DC chỉ hệ số downsampling $N$ trong Phương trình (8); ví dụ, (3,3)-DC nghĩa là $N^0=N^1=3$. Thước đo BPIC (Bytes-Per-Innermost-Chunk, số byte trên mỗi chunk trong cùng) cho thấy mỗi chunk được xác định động bởi H-Net 1-stage của chúng tôi gồm số byte tương đương với tokenizer GPT-2, dù mục tiêu đặt ra là $N^0=6$. Tất cả các layer Transformer trong các mạng $\mathcal{E}$ hoặc $\mathcal{D}$, cũng như LlamaByte, đều dùng Sliding Window Attention (SWA) với kích thước cửa sổ $1024$.*

| Model | Input | Tokenizer | $L^0$ | BPIC ($L^S / L^0$) | #Params | Architecture | `d_model` (D) |
|---|---|---|---|---|---|---|---|
| ***#FLOPs matched to GPT-3 Large*** | | | | | | | |
| Transformer | Token | GPT2 | 1792 | 4.6 | 760M | T24 | 1536 |
| LlamaByte | Byte | --- | 8192 | 1.0 | 210M | T16 | 1024 |
| MambaByte | Byte | --- | 8192 | 1.0 | 190M | M28 | 1024 |
| SpaceByte | Byte | Spacelike | 8192 | 6.0 | 570M | T8+T16+T8 | 768, 1536 |
| SpaceByte++ | Byte | Spacelike | 8192 | 6.0 | 850M | M4+T28+M4 | 1024, 1536 |
| H-Net (pool) | Byte | 6-Pool | 8192 | 6.0 | 850M | M4+T28+M4 | 1024, 1536 |
| H-Net (space) | Byte | Spacelike | 8192 | 6.0 | 850M | M4+T28+M4 | 1024, 1536 |
| H-Net (1-stage) | Byte | 6-DC | 8192 | 4.8 | 680M | M4+T22+M4 | 1024, 1536 |
| H-Net (2-stage) | Byte | (3,3)-DC | 8192 | 7.0 | 870M | M4+T1M4+T26+M4T1+M4 | 1024, 1024, 1536 |
| ***#FLOPs matched to GPT-3 XL*** | | | | | | | |
| Transformer | Token | GPT2 | 1792 | 4.6 | 1.3B | T24 | 2048 |
| SpaceByte++ | Byte | Spacelike | 8192 | 6.0 | 1.6B | M4+T31+M4 | 1024, 2048 |
| H-Net (space) | Byte | Spacelike | 8192 | 6.0 | 1.6B | M4+T31+M4 | 1024, 2048 |
| H-Net (1-stage) | Byte | 6-DC | 8192 | 4.7 | 1.3B | M4+T24+M4 | 1024, 2048 |
| H-Net (2-stage) | Byte | (3,3)-DC | 8192 | 6.9 | 1.6B | M4+T1M4+T27+M4T1+M4 | 1024, 1536, 2048 |

Trước hết, chúng tôi mô tả quy trình thí nghiệm chung cho language modeling (mô hình hóa ngôn ngữ), được dùng cho phần lớn các thí nghiệm của chúng tôi.
Trong Mục 3.1, chúng tôi đánh giá trên một tập dữ liệu tiếng Anh chất lượng cao, cho thấy hiệu năng mạnh hơn đáng kể so với các baseline, cũng như độ bền vững (robustness) và khả năng diễn giải (interpretability) tốt hơn nhờ tránh được tokenization.
Trong Mục 3.2, chúng tôi mở rộng việc đánh giá sang các tập dữ liệu đa dạng gồm tiếng Trung, code và DNA, với mức cải thiện hiệu năng thậm chí còn lớn hơn, chứng tỏ tính linh hoạt của H-Net như một kiến trúc mô hình chuỗi tổng quát.
Trong Mục 3.3, chúng tôi trình bày các ablation toàn diện nhằm nghiên cứu từng thành phần kiến trúc riêng lẻ và các lựa chọn thiết kế.

**Models (Các mô hình).** Chúng tôi so sánh với một Transformer tokenized tiêu chuẩn theo kiến trúc Llama [Llama2; Llama3].[^2-1]
Ngoài ra, chúng tôi còn so sánh với một số baseline ở mức byte:

- MambaByte [MambaByte] là một mô hình isotropic (đẳng hướng, không phân cấp) chỉ dùng các layer Mamba-2.
- LlamaByte là một mô hình isotropic chỉ dùng các layer Transformer.
- SpaceByte [SpaceByte] đại diện cho kiến trúc phân cấp kinh điển với giám sát boundary từ bên ngoài (external boundary supervision), thực hiện chunking tại các dấu cách và các byte "giống dấu cách" (space-like).[^2-2]
  Trên tiếng Anh, heuristic dựa trên ký tự phân tách giống dấu cách này về mặt thực nghiệm có tỉ lệ trung bình là $6.0$ byte mỗi chunk.
- SpaceByte++ là phiên bản sửa đổi SpaceByte của chúng tôi, bao gồm các thay đổi kiến trúc của chúng tôi đối với cấu trúc phân cấp (từ Mục 2.1).
  Cụ thể, nó thay các mạng encoder/decoder bên ngoài bằng Mamba-2, và điều chỉnh nhẹ số layer cũng như độ rộng để khớp với các mô hình H-Net bên dưới.
- H-Net (space) cải thiện thêm SpaceByte++ bằng các cải tiến huấn luyện của chúng tôi cho mạng (Mục 2.3), cụ thể là thêm norm sau mỗi mạng (post-network norm), residual projection và hệ số nhân learning rate (learning rate multiplier) cho các mạng bên ngoài. H-Net (space) chỉ khác H-Net đầy đủ của chúng tôi ở hàm chunking.
- H-Net (pool) là một baseline nhằm ablate tác động của một chiến lược chunking đơn giản là gộp (pool) cứ mỗi $k$ token, được kỳ vọng là yếu hơn tất cả các chiến lược chunking phụ thuộc dữ liệu (data-dependent).
- H-Net (1-stage) là phương pháp H-Net đầy đủ của chúng tôi với DC được học end-to-end (Mục 2.2) với mục tiêu nén $N^0=6$.
- H-Net (2-stage) là phương pháp H-Net đầy đủ của chúng tôi, được lặp thành hai stage lồng nhau với $N^0=3, N^1=3$.

Chúng tôi cung cấp kết quả cho hai quy mô mô hình, *Large (L)* và *XL*.
Mỗi quy mô được khớp FLOP với biến thể GPT-3 [GPT3] tương ứng (tức là GPT-3 L và GPT-3 XL) của Transformer tokenized (lần lượt $760$M và $1.3$B tham số).

**Experimental Setup (Thiết lập thí nghiệm).** Theo thông lệ đã được thiết lập [ByT5; MambaByte; SpaceByte], chúng tôi đo hiệu năng bằng bits-per-byte (BPB) để đảm bảo có thể so sánh giữa các cách biểu diễn đầu vào khác nhau.
Với các mô hình tokenized, điều này đơn giản là chuẩn hóa lại tổng negative log likelihood của một chuỗi (tính theo token) theo tổng số byte.
Ngoài ra, chúng tôi kiểm soát một cách có hệ thống ngân sách dữ liệu và compute cho mọi mô hình (xem Bảng 1), khớp cẩn thận tất cả các mô hình về cả **bytes-per-batch** (số byte mỗi batch) lẫn **FLOPs-per-byte** (số FLOPs mỗi byte):[^2-3]

- Data Budget (Ngân sách dữ liệu): Chúng tôi huấn luyện mọi mô hình trên tập con 100B token được lấy mẫu từ tập dữ liệu FineWeb-Edu [FineWeb-Edu].
  Tất cả các mô hình không dùng tokenizer (tokenizer-free) xử lý $8192$ byte mã hóa `utf-8` mỗi chuỗi, trong khi Transformer dùng $1792$ token từ tokenizer GPT2 (xấp xỉ tương đương $8192$ byte).
  Chúng tôi dùng batch size $256$ cho mọi mô hình; tổng batch size vừa dưới $0.5$M token mỗi batch đối với baseline BPE Transformer, gần khớp với các quy trình từ các công trình trước [Mamba].
- Compute Budget (Ngân sách compute): Để tính FLOPs, chúng tôi theo phương pháp luận tiêu chuẩn [Chinchilla] với phần mở rộng cho các layer Mamba-2 (xem Phụ lục B).
  Chúng tôi lấy #FLOPs của Transformer tokenized bằng BPE làm tham chiếu, và số layer của các mô hình khác được điều chỉnh tương ứng để khớp với #FLOPs tham chiếu.

Việc huấn luyện dùng optimizer AdamW [AdamW] với lịch learning rate warmup-stable-decay (WSD) [WSD] gồm $10\%$ warmup tuyến tính và $20\%$ decay theo nghịch đảo căn bậc hai (inverse-square-root decay) [Inverse-Square-Root-Decay].
Theo [hagele2024scaling], vốn khuyến nghị dùng WSD scheduler với learning rate cực đại bằng một nửa so với lịch cosine, chúng tôi dùng learning rate cao hơn $2.5\times$ so với tiêu chuẩn của GPT-3 [GPT2]; điều này tương ứng với một nửa learning rate cực đại dùng trong [Mamba], cho ra $6.25 \times 10^{-4}$ đối với các mô hình quy mô *Large* và $5.0 \times 10^{-4}$ đối với các mô hình quy mô *XL*.
Chi tiết kiến trúc bao gồm gated MLP [Llama2] trong tất cả các layer Transformer và các layer Mamba của main network, trong khi các layer Mamba trong $\mathcal{E}$ và $\mathcal{D}$ không có MLP.[^2-4]
Với các layer Transformer trong $\mathcal{E}$ và $\mathcal{D}$, chúng tôi dùng Sliding Window Attention (SWA) [longformer] với kích thước cửa sổ $1024$.
Như đã thảo luận ở Mục 2.1, $\mathcal{E}$ và $\mathcal{D}$ chủ yếu gồm các layer Mamba-2.

[^2-1]: Mô hình này được gọi là "Transformer++" trong [Mamba]; vì đến nay nó đã được thiết lập vững chắc, chúng tôi bỏ "++".

[^2-2]: BLT là một kiến trúc khác có giám sát từ bên ngoài, dùng entropy thay vì các ký tự phân tách, nhưng đáng tiếc là quá phức tạp để thiết lập và kiểm soát như một baseline. Chúng tôi tin rằng phương pháp dựa trên ký tự phân tách có tính cạnh tranh rất cao. Xem Phụ lục A.1.3.

[^2-3]: Một cách khác để hiểu điều này là mọi mô hình đều thấy chính xác cùng một dữ liệu nền tảng (bất kể tokenization) trong mỗi minibatch, và mọi mô hình đều nhắm đến việc dùng cùng một số FLOPs trong mỗi lượt forward/backward.

[^2-4]: Giống như trong các block Mamba [Mamba] và Mamba-2 [Mamba2] gốc, các layer Mamba của chúng tôi có khoảng $6(D^s)^2$ tham số và các layer Transformer có $12(D^s)^2$ tham số ở stage $s$.

### 3.1 Language Modeling (Mô hình hóa ngôn ngữ)

**Training Curves (Đường cong huấn luyện).** Hình 3 trình bày chỉ số BPB trên tập validation trong suốt quá trình huấn luyện cho cả hai quy mô mô hình Large và XL.

**Large Scale (Quy mô Large).** Ở quy mô *Large*, chúng tôi ghi nhận các so sánh sau.

- Tất cả các mô hình isotropic đều kém xa các mô hình phân cấp. Trong số đó, **MambaByte** tốt hơn đáng kể so với **LlamaByte**, cả biến thể sliding window attention (SWA) được khớp FLOP lẫn thậm chí biến thể global attention được khớp dữ liệu nhưng dùng $2\times$ FLOPs.
- **H-Net (pool)** kém hơn nhiều so với tất cả các biến thể H-Net khác, xác nhận rằng chunking với độ rộng cố định là không hiệu quả.
- **SpaceByte** kém hơn nhiều so với **SpaceByte++**, xác nhận chiến lược thiết kế mạng của chúng tôi cũng như việc dùng Mamba trong các mạng bên ngoài (Mục 2.1).
  Đến lượt mình, **SpaceByte++** lại kém hơn **H-Net (space)**, xác nhận các kỹ thuật lan truyền tín hiệu (signal propagation) cải tiến của chúng tôi (Mục 2.3).
- **H-Net (space)** là một mô hình rất mạnh, đạt tới hiệu năng của **BPE Transformer**, xác nhận tác dụng của các chiến lược chunking phụ thuộc dữ liệu kết hợp với một kiến trúc phân cấp được thiết kế tốt.
- **H-Net (1-stage)** mạnh hơn **H-Net (space)**, xác nhận rằng cơ chế dynamic chunking của chúng tôi học thành công cách phân đoạn dữ liệu theo cách *phụ thuộc ngữ cảnh* (context-dependent), vượt trội hơn các heuristic mạnh.
- **H-Net (2-stage)** tốt hơn đáng kể so với **H-Net (1-stage)**, xác nhận rằng dynamic chunking lặp lại có khả năng học một hệ phân cấp lồng nhau gồm các đặc trưng hữu ích, và tận dụng compute cũng như tham số hiệu quả hơn nữa.

**XL Scale (Quy mô XL).** Ở quy mô XL, chúng tôi xem xét kỹ hơn và chỉ so sánh nhóm phương pháp mạnh nhất: SpaceByte++, H-Net (space), H-Net (1-stage) và H-Net (2-stage).

Các xu hướng giống như ở quy mô *Large* vẫn đúng.
Baseline SpaceByte++ của chúng tôi mạnh, nhưng kém hơn một chút so với baseline BPE Transformer.
Mặt khác, **tất cả các phương pháp H-Net ở mức byte đều khởi đầu kém hơn Transformer ở mức token, nhưng scale tốt hơn sau khi có đủ dữ liệu.**
H-Net (space), H-Net (1-stage) và H-Net (2-stage) lần lượt vượt qua Transformer tokenized chỉ sau $200$B byte, $100$B byte và $30$B byte.
Sau các điểm này, lợi thế hiệu năng của H-Net ngày càng nới rộng, chứng tỏ rằng lợi ích của dynamic chunking có thể học được càng được củng cố khi có thêm dữ liệu huấn luyện, vì mô hình liên tục tinh chỉnh chiến lược chunking của mình.

![Hình 3](fig/bpb_curve.png)

*Hình 3: **Bits-per-byte (BPB) trên tập validation trong suốt quá trình huấn luyện** của các mô hình khác nhau ở quy mô Large ($760$M, bên trái) và XL ($1.3$B, bên phải) với ngân sách tính toán và dữ liệu huấn luyện được khớp nhau. Tất cả các mô hình trừ Transformer đều nhận đầu vào là byte thô (Transformer dùng tokenizer GPT-2). Các đường chấm dọc chỉ các điểm giao cắt nơi H-Net bắt đầu vượt trội Transformer dùng BPE tokenization định sẵn. Từ các đường cong, ta có thể thấy rõ: (1) tất cả các mô hình phân cấp (tức SpaceByte++, các biến thể H-Net) vượt trội các mô hình isotropic (tức Transformer, MambaByte, LlamaByte); (2) dynamic chunking mạnh hơn các tokenizer BPE; và (3) DC hiệu quả hơn các chiến lược chunking khác. Hơn nữa, biến thể 2-stage của H-Net luôn vượt trội 1-stage ở cả hai quy mô, chứng tỏ hiệu quả của các hệ phân cấp sâu hơn. Xem Bảng 1 để biết chi tiết kiến trúc.*

*Bảng 2: **So sánh hiệu năng zero-shot trên nhiều benchmark, tất cả đều được khớp về dữ liệu/FLOP.** Kết quả đánh giá trên bảy tác vụ downstream ở cả quy mô Large (760M) và XL (1.3B). GFLOPs/Byte được đo trong lúc đánh giá trên tập validation FineWeb-Edu. Xem Bảng 1 để biết chi tiết kiến trúc.*

| Model | Input | GFLOPs/Byte | F-Edu bpb ↓ | LMB. acc ↑ | Hella. acc_n ↑ | PIQA acc ↑ | ARC-e acc ↑ | ARC-c acc_n ↑ | Wino. acc ↑ | Open. acc_n ↑ | Average acc ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ***#FLOPs matched to GPT-3 Large*** | | | | | | | | | | | |
| Transformer | Token | 0.42 | 0.756 | 45.0 | 54.5 | <u>72.3</u> | <u>69.9</u> | <u>36.3</u> | 55.9 | 38.8 | 53.3 |
| LlamaByte | Byte | 0.42 | 0.859 | 37.0 | 40.5 | 64.7 | 55.1 | 26.7 | 52.3 | 32.4 | 44.1 |
| LlamaByte (Global) | Byte | 0.95 | 0.845 | 36.4 | 41.5 | 65.7 | 57.2 | 27.1 | 49.8 | 32.2 | 44.3 |
| MambaByte | Byte | 0.42 | 0.845 | 32.9 | 42.0 | 66.2 | 55.9 | 28.1 | 51.7 | 33.2 | 44.3 |
| SpaceByte | Byte | 0.41 | 0.791 | 43.0 | 49.0 | 69.0 | 63.3 | 33.5 | 53.3 | 35.0 | 49.4 |
| SpaceByte++ | Byte | 0.42 | 0.760 | **48.0** | 55.7 | 71.3 | 67.9 | 35.4 | 57.5 | 39.6 | <u>53.6</u> |
| H-Net (pool) | Byte | 0.42 | 0.780 | 43.2 | 54.7 | 69.7 | 67.9 | 34.7 | 54.8 | 36.4 | 51.6 |
| H-Net (space) | Byte | 0.42 | <u>0.755</u> | 46.7 | <u>55.9</u> | **72.4** | 68.8 | 34.6 | 57.6 | 38.0 | 53.4 |
| H-Net (1-stage) | Byte | 0.43 | <u>0.755</u> | 46.2 | 55.5 | 71.0 | 68.1 | 35.6 | <u>58.6</u> | <u>40.0</u> | <u>53.6</u> |
| H-Net (2-stage) | Byte | 0.43 | **0.743** | <u>46.9</u> | **57.4** | 72.0 | **71.7** | **39.2** | **60.4** | **40.6** | **55.5** |
| ***#FLOPs matched to GPT-3 XL*** | | | | | | | | | | | |
| Transformer | Token | 0.69 | 0.730 | 48.1 | 58.0 | 73.1 | 72.2 | 37.5 | 58.6 | 40.8 | 55.5 |
| SpaceByte++ | Byte | 0.72 | 0.733 | **51.3** | 60.1 | 72.4 | 71.8 | 38.0 | 58.5 | 40.6 | 56.1 |
| H-Net (space) | Byte | 0.70 | <u>0.726</u> | 50.3 | <u>61.5</u> | <u>73.6</u> | 72.4 | <u>40.2</u> | <u>60.2</u> | 41.8 | <u>57.1</u> |
| H-Net (1-stage) | Byte | 0.72 | 0.728 | 48.4 | 59.5 | 72.4 | <u>73.0</u> | 38.3 | 59.2 | <u>42.4</u> | 56.2 |
| H-Net (2-stage) | Byte | 0.69 | **0.715** | <u>50.5</u> | **62.2** | **73.7** | **74.2** | **42.2** | **60.5** | **44.0** | **58.2** |

*Bảng 3: **Đánh giá độ bền vững (robustness) trên HellaSwag với các nhiễu loạn văn bản (textual perturbation), tất cả đều được khớp về dữ liệu/FLOP.** Độ chính xác zero-shot trên năm loại nhiễu loạn khác nhau (AntSpeak, Drop, RandomCase, Repeat, UpperCase) đối với các mô hình chỉ được huấn luyện trên dữ liệu sạch, không có augmentation nhiễu. Kết quả tốt nhất và tốt thứ hai trong mỗi cột lần lượt được in đậm và gạch chân. Chỉ số Robustness Score cho thấy tất cả các mô hình ở mức byte đều bền vững trước các đầu vào văn bản đối kháng (adversarial) hơn so với Transformer dựa trên tokenizer. H-Net (2-stage) cho thấy độ bền vững được tăng cường đáng kể trước các nhiễu loạn văn bản, với độ chính xác trung bình cao nhất trên mọi loại nhiễu và Robustness Score cao nhất. Xem Bảng 1 để biết chi tiết kiến trúc, và Phụ lục D.1 để biết định nghĩa của Robustness Score.*

| Model | Input | HellaSwag AntSpeak | HellaSwag Drop | HellaSwag RandomCase | HellaSwag Repeat | HellaSwag UpperCase | Average ↑ | Robustness Score ↑ |
|---|---|---|---|---|---|---|---|---|
| ***#FLOPs matched to GPT-3 Large*** | | | | | | | | |
| Transformer | Token | <u>31.1</u> | 29.9 | 27.1 | 27.8 | 38.9 | 30.9 | 20.2 |
| LlamaByte (W1024) | Byte | 30.4 | 28.1 | 29.3 | 27.2 | 38.5 | 30.7 | 36.9 |
| LlamaByte (Global) | Byte | <u>31.1</u> | 28.1 | 29.7 | 27.3 | 39.0 | 31.0 | 36.6 |
| MambaByte | Byte | 29.8 | 27.9 | 29.9 | 27.1 | 39.6 | 30.9 | 34.5 |
| SpaceByte | Byte | 30.7 | 29.8 | 33.5 | 29.5 | 47.8 | 34.3 | 38.1 |
| SpaceByte++ | Byte | 31.0 | 30.9 | 35.8 | 29.3 | 54.0 | 36.2 | 36.4 |
| H-Net (pool) | Byte | 30.5 | <u>31.2</u> | 35.4 | 29.6 | 53.4 | 36.1 | 37.3 |
| H-Net (space) | Byte | 30.8 | <u>31.2</u> | <u>38.6</u> | 29.4 | 54.0 | <u>36.8</u> | <u>38.2</u> |
| H-Net (1-stage) | Byte | **31.2** | 31.1 | 35.4 | <u>29.9</u> | <u>54.1</u> | 36.4 | 37.2 |
| H-Net (2-stage) | Byte | 30.8 | **32.1** | **39.3** | **30.4** | **57.1** | **38.0** | **39.0** |
| ***#FLOPs matched to GPT-3 XL*** | | | | | | | | |
| Transformer | Token | **31.6** | 30.7 | 28.0 | 28.5 | 43.0 | 32.3 | 22.2 |
| SpaceByte++ | Byte | 30.9 | 32.1 | 40.3 | 30.6 | 58.5 | 38.5 | 38.5 |
| H-Net (space) | Byte | <u>31.2</u> | <u>33.2</u> | <u>41.9</u> | <u>31.8</u> | <u>60.7</u> | <u>39.8</u> | <u>40.5</u> |
| H-Net (1-stage) | Byte | 30.9 | 32.7 | 39.2 | 31.2 | 58.4 | 38.6 | 39.5 |
| H-Net (2-stage) | Byte | 31.1 | **34.7** | **44.1** | **33.0** | **61.7** | **40.9** | **42.8** |

**Downstream Evaluations (Đánh giá downstream).** Bảng 2 trình bày độ chính xác zero-shot trên nhiều benchmark downstream đa dạng [LAMBADA; HellaSwag; PIQA; ARC; WinoGrande; OpenBookQA] bằng `lm-evaluation-harness` [LMEvalHarness] cho các mô hình ở quy mô Large và XL.
SpaceByte++, H-Net (space) và H-Net (1-stage) đều có hiệu năng tương đương BPE Transformer ở quy mô *Large*, và vượt trội nhẹ ở quy mô *XL*, nhất quán với các đường cong huấn luyện sát nhau của chúng (và có thể phản ánh một phần nhiễu trong các phép đánh giá).

**H-Net (2-stage) luôn đạt hiệu năng cao nhất trên hầu hết các tác vụ**, vượt baseline Transformer lần lượt $2.2$% và $2.6$% ở quy mô *Large* và *XL*.
Đáng chú ý, H-Net (2-stage) cỡ *Large* đạt bằng hiệu năng downstream trung bình của BPE Transformer cỡ *XL*.

**Robustness to Textual Perturbations (Độ bền vững trước nhiễu loạn văn bản).** Bảng 3 đánh giá độ bền vững của mô hình trên HellaSwag với nhiều loại nhiễu loạn văn bản khác nhau, theo quy trình của BLT [BLT].
Điều quan trọng là đây chính là các checkpoint được huấn luyện trên dữ liệu FineWeb-Edu sạch đã dùng để đánh giá ở Bảng 2, không có bất kỳ hình thức trộn dữ liệu đặc biệt hay augmentation nào có thể cải thiện độ bền vững ở mức ký tự.
H-Net (2-stage) thể hiện độ bền vững được cải thiện đáng kể so với tất cả các baseline, với khoảng cách hiệu năng vượt quá những gì quan sát được trên các benchmark tiêu chuẩn.

**Visualization of Tokenized Positions (Trực quan hóa các vị trí được tokenize).** Trong Hình 4, chúng tôi trình bày trực quan hóa các boundary được H-Net (1-stage) và H-Net (2-stage) vẽ ra một cách động.
Phần trực quan hóa cho thấy một số nhận định về cách mô hình quyết định boundary.

- *Hành vi của mô hình một stage (single-stage behavior):* H-Net (1-stage) chủ yếu đặt boundary tại các ký tự khoảng trắng (whitespace), gần như phản chiếu các ký tự phân tách mà SpaceByte dùng.
  Điều này cho thấy H-Net học được rằng ranh giới từ (word boundary) biểu thị các đơn vị ngữ nghĩa tự nhiên trong văn bản.
  Việc hội tụ về các boundary giống dấu cách này, được khám phá thuần túy qua huấn luyện end-to-end, ngược lại cũng xác nhận hiệu năng thực nghiệm mạnh của SpaceByte.
- *Các mẫu chunking phân cấp (hierarchical chunking patterns):* Stage đầu tiên của H-Net (2-stage) kết hợp các boundary giống dấu cách với vài ký tự đầu tiên của mỗi từ.
  Chiến lược này giúp ích cho mô hình vì một khi các vị trí đầu của một từ đã được xác định, các ký tự còn lại trở nên rất dễ dự đoán.
- *Chunking nhận biết nội dung (content-aware chunking):*
  Người ta có thể đặt câu hỏi liệu các quyết định chunking của H-Net có tuân theo các quy tắc tĩnh hay không, chẳng hạn chỉ vẽ boundary tại một số byte cố định nhất định (ví dụ khoảng trắng).
  Tuy nhiên, như thể hiện trong hình, H-Net thường gộp nhiều từ và các ký tự giống dấu cách dựa trên nội dung (các ví dụ gồm `the backbone`, `such as` và `(ii)`).
- *Hành vi khi có nhiễu loạn (perturbation behavior):*
  Hình 14 cho thấy cùng ví dụ đó với các nhiễu loạn văn bản như loại bỏ khoảng trắng, qua đó thể hiện rõ hơn rằng các boundary do H-Net vẽ ra dựa trên nội dung và ngữ cảnh. Cụ thể, nó thường vẫn chunk giữa các từ có nghĩa ngay cả khi dấu cách bị loại bỏ.

![Hình 4 (a)](fig/one_stage.png)

*(a) H-Net (1-stage), dùng $6$-DC.*

![Hình 4 (b)](fig/two_stage.png)

*(b) H-Net (2-stage), dùng (3,3)-DC.*

*Hình 4: **Trực quan hóa các boundary do H-Net vẽ ra.** Các con số phía trên chỉ giá trị byte, và các ô tô màu chỉ những vị trí có $b_t = 1$. **(a)** H-Net (1-stage) có xu hướng vẽ boundary tại các byte giống dấu cách, rất giống với SpaceByte. **(b)** Các boundary của stage đầu tiên trong H-Net (2-stage) tập trung vào các byte giống dấu cách, cũng như các ký tự bắt đầu của mỗi từ. Stage thứ hai của H-Net (2-stage) chunk văn bản thành các đơn vị có ý nghĩa hơn, chẳng hạn các từ hoặc các số thứ tự (tức `'(ii)'`). Chúng ta cũng có thể thấy nó thường chunk nhiều từ tạo thành một nhóm ngữ nghĩa; ví dụ, `'the backbone'` và `'such as'`.*

### 3.2 Alternate Language Datasets (Các tập dữ liệu ngôn ngữ khác)

![Hình 5](fig/bpb_chinese_code.png)

*Hình 5: **Bits-per-byte (BPB) trên tập validation trong suốt quá trình huấn luyện cho mô hình hóa tiếng Trung và code.** H-Net (space) và H-Net (2-stage) hoạt động ở mức byte, trong khi các Transformer dùng tokenizer Llama-3 vốn được thiết kế cho đa ngôn ngữ. H-Net rõ ràng vượt trội cả Transformer lẫn H-Net (space) trong mô hình hóa tiếng Trung, ngôn ngữ không có các tín hiệu phân đoạn giống dấu cách, với BPB thấp hơn H-Net (space) trong suốt quá trình huấn luyện và vượt qua Transformer sau khoảng 25B byte. Trên code, cả H-Net (2-stage) và H-Net (space) đều vượt trội đáng kể BPE Transformer. Kết quả cuối cùng sau giai đoạn decay có thể xem ở Bảng 4.*

Bên cạnh language modeling thông thường, chúng tôi còn xem xét ba thiết lập language modeling khác: tiếng Trung, code và DNA. Ba thiết lập này đặt ra những thách thức riêng cho các pipeline language modeling truyền thống:

- Mỗi ký tự tiếng Trung gồm 3 byte mã hóa `utf-8` và tiếng Trung không có dấu cách tự nhiên; do đó, việc xây dựng vocabulary hay chọn boundary đòi hỏi sự cân nhắc đặc biệt.
- Code chứa nhiều khoảng trắng hơn hẳn so với ngôn ngữ thông thường, cho phép nén tốt hơn nếu được xử lý đúng cách.
  Nó cũng có cấu trúc phân cấp tiềm ẩn có thể được tận dụng để cải thiện khả năng suy luận.
- DNA không có bất kỳ tín hiệu tokenization tự nhiên nào và thay vào đó phải được xử lý dưới dạng các cặp base (base pair) thô.

H-Net có thể hoạt động trên dữ liệu thô mà không cần các đặc trưng thủ công (dù là vocabulary hay các tín hiệu phân tách); vì vậy nó cung cấp một kiến trúc tự nhiên có thể hoạt động một cách tự nhiên trên bất kỳ ngôn ngữ nào.

**Experimental setup for Chinese and code (Thiết lập thí nghiệm cho tiếng Trung và code).** Với tiếng Trung và code, chúng tôi dùng tập con 46B token từ FineWeb-Edu-Chinese-V2.1 [OpenCSG] và tập con Github từ Pile [pile] để huấn luyện ba mô hình ở quy mô GPT-3 *XL* 1.3B: H-Net (2-stage), H-Net (space) và Transformer.
Chúng tôi giữ nguyên số byte mỗi bước gradient (batch size 256 với 8192 byte mã hóa `utf-8` mỗi mẫu) như các thí nghiệm văn bản chính. Với H-Net (2-stage), chúng tôi dùng cùng tỉ lệ downsampling mục tiêu ($N^0=N^1=3$) như các thí nghiệm chính. Khác với BPE hay tokenization dựa trên ký tự giống dấu cách, vốn có tỉ lệ downsampling có thể dao động rất lớn tùy tập dữ liệu, H-Net cho phép dùng ngân sách compute tương đương mà không cần điều chỉnh nhiều. Với H-Net (space), chúng tôi dùng cùng định nghĩa về spacelike như bài báo SpaceByte gốc [SpaceByte], và với BPE, chúng tôi dùng tokenizer Llama3 [Llama3], vì tokenizer GPT2 đạt tỉ lệ downsampling rất kém trên cả hai tập dữ liệu. Dù đã có thay đổi này, cả H-Net (space) và Transformer (BPE) vẫn có tỉ lệ downsampling chênh lệch rất lớn giữa ngôn ngữ thông thường (chủ yếu là tiếng Anh), tiếng Trung và code. Ngược lại, H-Net có thể bám theo một tỉ lệ mục tiêu bất kể tập dữ liệu, chunk thành các khái niệm (concept) ở tỉ lệ phù hợp.

Ngay cả với tokenizer Llama3, chúng tôi nhận thấy H-Net (2-stage) scale tốt hơn BPE Transformer và H-Net (space) trên cả tiếng Trung lẫn code (Hình 5), và đạt mức nén thấp hơn sau giai đoạn decay (Bảng 4). Chúng tôi cũng đo hiệu năng của từng mô hình tiếng Trung trên phần tiếng Trung của XWinograd, một Winograd Schema Challenge đa ngôn ngữ [xwinograd], nơi H-Net (2-stage) tốt hơn đáng kể so với H-Net (space), và H-Net (space) lại tốt hơn Transformer (Bảng 4).

*Bảng 4: **Chi tiết kiến trúc và kết quả benchmark của các mô hình tiếng Trung và code.** BPIC (được định nghĩa ở Bảng 2) biểu thị mức nén giữa main network và stage ngoài cùng (byte). Mỗi H-Net dùng (3,3)-DC, nhắm tới tỉ lệ downsampling bên trong là $9$. Tuy nhiên, BPIC thu được khác biệt đáng kể, cho thấy code dễ nén hơn nhiều so với tiếng Trung. Về kết quả, H-Net (2-stage) hoạt động tốt hơn cả H-Net (space) lẫn BPE Transformer trên tiếng Trung, điều này được phản ánh trong các tác vụ downstream. Mặt khác, H-Net (2-stage) đạt hiệu năng tương đương H-Net (space) trên code, và cả hai mô hình H-Net đều tốt hơn đáng kể so với Transformer.*

| Model | Chinese BPIC | Chinese Main arch. | Chinese Val. BPB ↓ | Chinese XW-zh. acc. ↑ | Code BPIC | Code Main arch. | Code Val. BPB ↓ |
|---|---|---|---|---|---|---|---|
| Transformer | 3.62 | T15 | <u>0.7404</u> | 0.599 | 3.58 | T13 | 0.3376 |
| H-Net (space) | 3.38 | T19 | 0.7478 | <u>0.629</u> | 7.97 | T40 | <u>0.3163</u> |
| H-Net (2-stage) | 5.81 | T30 | **0.7032** | **0.663** | 7.23 | T28 | **0.3161** |

*Hình 6 (bảng bên trái): **Chi tiết mô hình và hiệu năng cuối cùng trên HG38.** Chúng tôi huấn luyện hai mô hình isotropic và hai mô hình H-Net, thay đổi kiến trúc main network (Transformer hoặc Mamba-2). Mỗi mô hình H-Net đều vượt trội mô hình isotropic tương ứng. Về mặt thực nghiệm, chúng tôi thấy kiến trúc encoder $\mathcal{E}^0=$ M3T1 vượt trội nhẹ so với encoder thuần Mamba-2 $\mathcal{E}^0=$ M4 (Phụ lục E.3).*

| Model / Architecture | Params. | Final ppl. ↓ |
|---|---|---|
| Transformer (T9) | 29M | 2.769 |
| Mamba-2 (M10) | 33M | 2.757 |
| H-Net (M3T1+T15+M4) | 64M | 2.705 |
| H-Net (M3T1+M15+M4) | 66M | 2.697 |

![Hình 6](fig/dna.png)

*Hình 6: **Hiệu năng scaling trên HG38** trong giai đoạn stable của quá trình huấn luyện. Mỗi mô hình H-Net đạt cùng perplexity trước decay (pre-decay) như mô hình isotropic tương ứng với lượng dữ liệu ít hơn khoảng $3.6\times$.*

![Hình 7](fig/abl_remove_components.png)

*Hình 7: **Nghiên cứu ablation về các thành phần chính của H-Net**, thể hiện BPB trên tập validation (trái) và tỉ lệ nén của stage thứ nhất $L^1/L^0$ (giữa) và stage thứ hai $L^2/L^1$ (phải) trong suốt quá trình huấn luyện. Dùng H-Net (2-stage), chúng tôi đánh giá tác động của việc loại bỏ ba thành phần: smoothing module (w/o smoothing), routing module dựa trên độ tương đồng (w/o cosine routing), và Straight-Through Estimator (w/o STE).*

**DNA (Human Genome) (DNA – bộ gen người).** DNA là một thiết lập vừa mang đến triển vọng độc đáo vừa đặt ra thách thức cho mô hình hóa phân cấp.
Thứ nhất, các token được thiết kế thủ công không hoạt động tốt trên DNA do thiếu các tín hiệu phân đoạn.
Ngoài ra, cùng một chuỗi base pair có thể đảm nhận các chức năng khác nhau (ví dụ tùy thuộc vào việc cặp đó có nằm trong một gen hay không).
Do đó, một cách tiếp cận ngây thơ dựa trên BPE cũng có thể không hiệu quả.
Mặt khác, DNA *có thể* thể hiện cấu trúc ở độ phân giải cao hơn (ví dụ codon, các yếu tố điều hòa khác nhau), cho thấy còn dư địa cho mô hình hóa phân cấp có nguyên tắc.
Thật vậy, các mô hình DNA hiện đại nhất (state-of-the-art) [Evo2] hoạt động trực tiếp trên các base pair (A, C, G, T) với cấu trúc phân cấp ngầm định.

Vì vậy, chúng tôi đánh giá bốn mô hình trên DNA: hai mô hình isotropic (thuần Transformer và thuần Mamba-2) hoạt động ở mức base pair, và hai mô hình H-Net (1-stage) tương ứng với Transformer và Mamba-2 làm main network.
Mỗi mô hình được huấn luyện trên tập dữ liệu HG38 với learning rate $5\cdot 10^{-3}$ cho các module ở độ phân giải base pair.
Với các mô hình H-Net, chúng tôi dùng tỉ lệ downsampling $N^0 = 3$.
Tất cả các mô hình được huấn luyện với $d_{\text{model}}$ bằng $512$, giá trị này được dùng cho tất cả các module isotropic của H-Net (bao gồm cả main network).

Các công trình trước đã cho thấy SSM có khả năng mô hình hóa DNA tốt hơn so với Transformer [Mamba], và chúng tôi thấy hiệu ứng này vẫn được giữ nguyên khi so sánh Transformer với Mamba-2 làm main network (xem Hình 6).
Phát hiện này gợi ý rằng các nguyên tắc lựa chọn layer hiện có có thể được áp dụng khi quyết định kiến trúc main network.
Trên thực tế, bằng cách so sánh trực tiếp các đường cong perplexity trong giai đoạn stable của quá trình huấn luyện (Hình 6), chúng tôi thấy các mô hình H-Net có thể đạt hiệu năng tương đương các mô hình isotropic với lượng dữ liệu ít hơn $3.6\times$, một phát hiện đúng với cả hai lựa chọn kiến trúc main network.

![Hình 8](fig/abl_enc_dec_combination.png)

*Hình 8: **Ablation kiến trúc encoder-decoder với đầu vào là byte thô.** BPB trên tập validation (trái) và tỉ lệ nén $L^1/L^0$ (phải) của H-Net (1-stage) trong suốt quá trình huấn luyện. Chúng tôi đánh giá bốn cấu hình encoder-decoder ($\mathcal{E}^0-\mathcal{D}^0$): M4-M4, M2T1-T1M2 và T1M2-M2T1, và T2-T2, trong đó M ký hiệu các layer Mamba và T ký hiệu các layer Transformer.*

### 3.3 Ablation Studies (Các nghiên cứu ablation)

Với các nghiên cứu ablation, chúng tôi dùng H-Net ở quy mô *Large* theo các cấu hình trong Bảng 1, huấn luyện trên $36$B token được lấy mẫu ngẫu nhiên từ FineWeb-Edu.

**Importance of Components in H-Net (Tầm quan trọng của các thành phần trong H-Net).** Hình 7 minh họa tác động của từng thành phần kiến trúc lên cả hiệu năng mô hình lẫn độ ổn định của tỉ lệ nén ($L^{s+1}/L^s$) trong quá trình huấn luyện.
Chúng tôi thực hiện ba ablation có mục tiêu: (i) dùng upsampling trực tiếp $\tilde{z}_t = \hat{z}_t$ bằng cách loại bỏ smoothing module (*w/o smoothing*), (ii) thay routing module dựa trên cosine similarity có tỉ lệ (scaled cosine similarity) bằng việc dự đoán xác suất trực tiếp từ từng đầu vào riêng lẻ (*w/o cosine routing*), và (iii) bỏ qua straight-through estimator trong Phương trình (7) (w/o STE).

Smoothing module tỏ ra thiết yếu cho động lực huấn luyện ổn định.
Không có module này, tỉ lệ nén dao động mạnh trong suốt quá trình huấn luyện, khiến mô hình không thể học được các boundary chunking nhất quán.
Sự bất ổn này biểu hiện trực tiếp thành suy giảm hiệu năng đáng kể, khẳng định rằng dòng gradient trơn qua quá trình giải nén (decompression) là then chốt cho việc học end-to-end hiệu quả.
Dù kém quan trọng hơn smoothing module, cả routing module dựa trên độ tương đồng lẫn phép toán STE đều thể hiện tầm quan trọng đối với độ ổn định huấn luyện và hiệu năng cuối cùng.
Các thành phần này giúp duy trì tỉ lệ nén nhất quán và dẫn đến các mẫu chunking dễ diễn giải hơn.
Cách tiếp cận dựa trên độ tương đồng đặc biệt giúp mô hình xác định được các ranh giới ngôn ngữ tự nhiên (ví dụ khoảng trắng, subword) bằng cách so sánh các biểu diễn kề nhau thay vì đưa ra các dự đoán riêng lẻ, tách biệt.

**Encoder & Decoder Layer Selection (Lựa chọn layer cho encoder và decoder).** Thành phần các layer trộn chuỗi (sequence mixing layer) trong encoder và decoder của H-Net ảnh hưởng đáng kể đến cả hiệu quả nén lẫn năng lực mô hình hóa.
Chúng tôi đánh giá một cách có hệ thống các tổ hợp kiến trúc khác nhau bằng H-Net (1-stage), trong khi giữ nguyên mọi cấu hình khác như trong Bảng 1.
Bốn cặp encoder-decoder ($\mathcal{E}^0$-$\mathcal{D}^0$) khác nhau được thử nghiệm: M4-M4, M2T1-T1M2, T1M2-M2T1 và T2-T2, trong đó M ký hiệu một layer Mamba-2 và T ký hiệu một layer Transformer.
Các tổ hợp này được chọn bằng cách giữ tính đối xứng và thay mỗi layer Transformer bằng hai layer Mamba-2, vì chúng có số tham số tương đương --- $12D^2$ cho Transformer ($4D^2$ cho cơ chế attention và $8D^2$ cho một MLP) so với $\approx 6D^2$ cho mỗi layer Mamba-2 (không có MLP).

Hình 8 và Hình 9 cho thấy các layer Mamba là thiết yếu để xử lý chuỗi byte hiệu quả.
Với cả H-Net lẫn SpaceByte++, **cấu hình thuần Transformer (T2-T2) cho hiệu năng tệ nhất, với khoảng cách rất xa, dù dùng nhiều FLOPs hơn** (nó cũng nén chuỗi kém so với các cấu hình khác, do đó dùng nhiều compute hơn trong main network).
Cấu hình này gặp khó khăn trong việc nén chuỗi byte hiệu quả, dẫn đến cả lãng phí tính toán lẫn suy giảm hiệu năng mô hình hóa.
Hiệu năng cải thiện đơn điệu khi tăng số layer Mamba được phân bổ, đạt kết quả tối ưu với hiệu quả nén cao nhất ở cấu hình thuần Mamba (M4-M4).
Những phát hiện này phù hợp với các nghiên cứu gần đây chứng minh lợi thế của SSM so với Transformer trong mô hình hóa chuỗi ở mức chi tiết (fine-grained) [SaShiMi; Caduceus], như được củng cố bởi hiệu năng vượt trội của MambaByte so với LlamaByte trong Hình 3.

![Hình 9 (trái)](fig/abl_enc_dec_combination_spacebyte.png)

*Hình 9 (trái): **Ablation kiến trúc encoder-decoder của SpaceByte++ với đầu vào là byte thô.** Chúng tôi đánh giá bốn cấu hình encoder-decoder ($\mathcal{E}^0-\mathcal{D}^0$): M4-M4, M2T1-T1M2 và T1M2-M2T1, và T2-T2, trong đó M ký hiệu các layer Mamba và T ký hiệu các layer Transformer.*

![Hình 9 (phải)](fig/abl_enc_dec_combination_BPE.png)

*Hình 9 (phải): **Ablation kiến trúc encoder-decoder với đầu vào đã được tokenize bằng BPE.** Giả sử tokenizer GPT-2 đóng vai trò encoder-decoder ngoài cùng (tức $\mathcal{E}^0$-$\mathcal{D}^0$), chúng tôi đánh giá sáu tổ hợp $\mathcal{E}^1$-$\mathcal{D}^1$: M6-M6, M4T1-T1M4, T1M4-M4T1, M2T2-T2M2, T2M2-M2T2 và T3-T3.*

Một câu hỏi tự nhiên nảy sinh: tầm quan trọng của các layer Mamba (i) xuất phát cụ thể từ việc **xử lý đầu vào byte ở mức chi tiết**, hay (ii) vì **chúng tốt hơn trong việc nén thông tin để đưa vào stage tiếp theo, ngay cả ở độ phân giải đầu vào thô hơn**?
Để kiểm chứng các giả thuyết này, chúng tôi huấn luyện một H-Net 1-stage trên đầu vào *đã được tokenize bằng BPE* bởi tokenizer GPT-2.
Sau đó chúng tôi đánh giá sáu tổ hợp encoder-decoder khác nhau.

- Nếu giả thuyết (i) đúng, chúng ta sẽ kỳ vọng các tổ hợp layer Mamba/Transformer khác nhau trong encoder/decoder có hiệu năng tương tự nhau, vì đã biết rằng chúng có hiệu năng tương tự trong language modeling tokenized tiêu chuẩn.
- Nếu giả thuyết (ii) đúng, chúng ta sẽ kỳ vọng các encoder/decoder có dùng một số layer Mamba sẽ tốt hơn so với chỉ dùng layer Transformer.

Như được thể hiện trong Hình 9, các layer Mamba tỏ ra quan trọng đáng kể ngay cả khi xử lý token BPE thay vì byte thô, cung cấp bằng chứng cho giả thuyết thứ hai.

Chúng tôi giả thuyết rằng lợi thế nhất quán này trên các mức độ chi tiết đầu vào khác nhau xuất phát từ những khác biệt kiến trúc cơ bản giữa SSM và Transformer.
Trong khi Transformer tự nhiên lưu trữ toàn bộ key-value cache cho mọi vị trí, SSM được thiết kế để nén thông tin vào các state có kích thước cố định.
Kiến trúc thiên về nén này phù hợp một cách tự nhiên với cơ chế chunking của chúng tôi, vốn đòi hỏi tổng hợp nhiều vector đầu vào thành các biểu diễn hợp nhất.
Khả năng nén vốn có của các layer Mamba khiến chúng đặc biệt phù hợp với vai trò encoder và decoder trong kiến trúc phân cấp của chúng tôi [gu2025tradeoffs].
Dựa trên những phát hiện này, chúng tôi dùng các layer Mamba trong tất cả các encoder và decoder ở cấu hình H-Net cuối cùng, như chi tiết trong Bảng 1.

Những phát hiện này áp dụng được cho các cấu trúc phân cấp tổng quát hơn (chẳng hạn một H-Net 2-stage ở mức byte), trong trường hợp đó các layer encoder và decoder ngoài cùng ($\mathcal{E}^0$ và $\mathcal{D}^0$) đóng vai trò tương tự như tokenizer GPT-2, và các layer bên trong ($\mathcal{E}^1$ và $\mathcal{D}^1$) sẽ có những phát hiện tương tự về lợi ích từ việc dùng các layer Mamba.

**Hybrid Architectures for the Main Network (Kiến trúc hybrid cho main network).**

![Hình 10 (trái)](fig/hybrid.png)

*Hình 10 (trái): **Main network hybrid.** Bits-per-byte trong giai đoạn stable của quá trình huấn luyện, cho H-Net (2-stage) với main stage là Transformer và với main stage là hybrid. Main stage hybrid scale tốt hơn, tương tự các phát hiện đối với các mô hình ngôn ngữ dựa trên token tiêu chuẩn. Phát hiện này gợi ý rằng các nguyên tắc thiết kế cho mô hình isotropic (tokenized) có thể được chuyển sang các lựa chọn cho main network.*

![Hình 10 (phải)](fig/abl_moe.png)

*Hình 10 (phải): **So sánh với Mixtures-of-Experts.** So sánh bits-per-byte của H-Net (cả 1-stage và 2-stage) với LlamaByte-MoE, một mô hình MoE được khớp FLOPs và dùng số tham số tương đương H-Net (2-stage). Cả hai H-Net đều tốt hơn nhiều so với LlamaByte-MoE, ngụ ý rằng năng lực của H-Net không chỉ đến từ sparsity (tính thưa).*

Chúng tôi cũng muốn hiểu vai trò của việc lựa chọn kiến trúc trong main network.
Để làm điều này, chúng tôi so sánh H-Net (2-stage) với một mô hình giống hệt, trong đó chúng tôi thay chồng Transformer bằng một mô hình hybrid gồm cả 20 layer Mamba-2 và 7 layer Transformer xen kẽ theo tỉ lệ 3:1.
Các kiến trúc hybrid đã cho thấy triển vọng trong các mô hình isotropic (BPE) [NvidiaMambaHybrid], và tương tự cũng hoạt động tốt hơn khi làm main network trong lựa chọn của chúng tôi (Hình 10).

**Comparison to Mixture-of-Experts (So sánh với Mixture-of-Experts).** H-Net có thể được xem như một dạng dynamic sparsity (tính thưa động) tương tự Mixture-of-Experts (MoE), ở chỗ chúng có thể cải thiện hiệu năng bằng cách dùng nhiều tham số hơn, trong khi vẫn giữ nguyên tổng ngân sách FLOPs.
Chúng tôi muốn hiểu liệu lợi ích hiệu năng của nó có đơn thuần là do tăng sparsity hay không.
Chúng tôi so sánh với một phiên bản được làm thưa (sparsified) của LlamaByte (mô hình Transformer isotropic ở mức byte) ở quy mô *Large* với công thức Mixture-of-Experts tiêu chuẩn [MoE] và số tham số tương đương mô hình của chúng tôi (Hình 10).
Mặc dù sparsity có cải thiện hiệu năng của LlamaByte, nó vẫn kém xa cả H-Net (1-stage) lẫn H-Net (2-stage) được khớp FLOPs, ngay cả với số tham số tương đương.
Chúng tôi diễn giải kết quả này như sau: H-Net không chỉ đạt được sparsity, mà còn đạt được nó theo một cách *có ý nghĩa ngữ nghĩa hơn* (semantically meaningful), cho phép scale tốt hơn cả các phương pháp sparse tổng quát.


## 4 Discussion (Thảo luận)

**Related Work (Các công trình liên quan).** Bảng 5 tóm tắt các mô hình liên quan, đặc biệt là những mô hình được thúc đẩy bởi bài toán language modeling ở mức byte. Các phương pháp này được mô tả chi tiết trong Phụ lục A, nơi trình bày phần related work mở rộng.

**Distillation.** Đối với các kiến trúc mới, việc chứng minh rằng chúng có thể được distill từ các Transformer pretrained tiêu chuẩn có thể tạo ra những mô hình mới mạnh hơn với chi phí huấn luyện giảm đáng kể [MOHAWK]. Trong Phụ lục F, chúng tôi khảo sát điều này cho H-Net bằng cách khởi tạo main network từ một checkpoint Llama pretrained và học encoder network cùng decoder network. Với chưa đến 200B byte huấn luyện, mô hình thu được cho hiệu năng mạnh, tốt hơn nhiều so với khi huấn luyện từ đầu, dù vẫn kém hơn mô hình teacher. Quy trình distillation của chúng tôi có lẽ hiện là cách hiệu quả nhất để tạo ra một mô hình byte-level end-to-end, nhưng chúng tôi kỳ vọng rằng nó còn có thể được cải thiện thêm.

**Efficiency (Hiệu quả tính toán).** Do bản chất động của mô hình, việc làm cho cả lượt huấn luyện (training pass) lẫn bước inference trở nên hiệu quả đòi hỏi những cân nhắc khác biệt. Cài đặt của chúng tôi đã tích hợp sẵn một số kỹ thuật kỹ nghệ, chẳng hạn xử lý độ dài chuỗi thay đổi trong cùng một mini-batch bằng các kernel chuyên dụng do [FlashAttention2; Mamba2] cung cấp. Vì các cân nhắc kiến trúc khác nhau, rất khó so sánh với các pipeline tiêu chuẩn hơn; cài đặt hiện tại của chúng tôi có thể chậm hơn tới khoảng $2\times$ so với một mô hình isotropic trong quá trình huấn luyện.

Lưu ý rằng mức sử dụng bộ nhớ của mô hình chúng tôi cũng là động, khác với các mô hình chuỗi tiêu chuẩn, nên có thể xảy ra các trường hợp biên khác, chẳng hạn những batch "không may" chứa các chuỗi quá dài và làm tràn bộ nhớ thiết bị. Liên quan đến điều này, một khó khăn khi chạy từng bước (stepping) H-Net ở chế độ batch là các token khác nhau trong batch có thể đòi hỏi lượng tính toán khác nhau.

Chúng tôi tin rằng những cân nhắc như vậy không mang tính căn bản và sẽ là một chủ đề quan trọng của công việc tương lai; tương tự như cách các phương pháp dynamic sparsity và conditional compute có liên quan, chẳng hạn Mixture-of-Experts và speculative decoding [SpeculativeDecoding; SpeculativeSampling], đã được hưởng lợi từ nhiều năm cải tiến kỹ nghệ chuyên biệt.

**Deeper Hierarchies (Phân cấp sâu hơn).** H-Net là mô hình phân cấp *động* đầu tiên có thể lồng ghép chiến lược chunking của nó một cách *đệ quy* (xem Bảng 5 và Phụ lục A). Trong bài báo này, chúng tôi đã chỉ ra rằng việc lặp H-Net từ 0 stage (tức là một mô hình isotropic) lên 1 stage và từ 1 stage lên 2 stage cải thiện hiệu năng một cách nhất quán. Để đơn giản, chúng tôi hoàn toàn chưa thử một H-Net 3-stage. Kiểm tra xem H-Net có thể được lặp sâu hơn nữa hay không vẫn là một hướng cần khám phá ngay.

**Global Sequence Model Considerations (Các cân nhắc về mô hình chuỗi ở mức tổng thể).** Phần lớn nghiên cứu về kiến trúc mô hình chuỗi tập trung vào từng layer riêng lẻ, nơi các đánh đổi thường khá trực tiếp. Ví dụ, các mô hình recurrent như state space model [gu2023thesis; Mamba] và các biến thể linear attention [LA; GLA; DeltaNet; GatedDeltaNet] nén các chuỗi dài tùy ý vào hidden state có kích thước cố định, mang lại hiệu quả cao hơn nhưng phải đánh đổi khả năng truy xuất thông tin chính xác (ví dụ gặp khó khăn với recall [RepeatAfterMe]).

Tuy nhiên, H-Net là một thiết kế kiến trúc *tổng thể* (global), vừa trực giao với, vừa có thể tương tác với lựa chọn các layer riêng lẻ. Ví dụ, sử dụng phân cấp sâu hơn chỉ với các layer recurrent sẽ giữ được chi phí tính toán tuyến tính (theo độ dài chuỗi) nhưng với kích thước state *logarit*, tương tự các layer mô hình chuỗi mới hơn như log-linear attention [LogLinearAttn] và Prefix Scannable Models [PrefixScannableModels], nhưng với các phân cấp động. Tương tự, việc nén đệ quy độ dài chuỗi có thể làm giảm bớt hạn chế của chúng trong việc truy xuất trên các chuỗi dài. Điều này có thể được xem như một dạng *phân bổ state động* (dynamic state allocation). Bài báo này chưa tập trung vào những hệ quả như vậy, đây có thể là một hướng nghiên cứu trong tương lai.

**Long Context.** Tương tự, một tác động của cấu trúc phân cấp tổng thể có thể là cải thiện khả năng long context, vốn là một động lực phổ biến của các mô hình phân cấp [CW-RNN; DilatedRNN]. Phần lớn nghiên cứu về mô hình chuỗi lại tập trung vào long context ở mức layer [hyena; Mamba; Transformer], và chúng tôi giả thuyết rằng H-Net có thể mang lại những cải thiện long context tổng quát theo một hướng trực giao.

**Latent Test-Time Compute.** Các kỹ thuật test-time compute, tiêu biểu là Chain-of-Thought [CoT], đã được chứng minh là cải thiện hiệu năng mô hình trên nhiều benchmark suy luận [S1; o1preview]. Các công trình gần đây đã khám phá việc đưa các biểu diễn ẩn (latent representation, thay vì chỉ token) vào quá trình suy luận [coconut], mà đỉnh cao là các mô hình "recurrent depth" triển khai (roll out) một RNN qua bao nhiêu bước cần thiết trước khi phát ra một token [ReccurentDepth]. Như đã thảo luận trong Mục 2.4, H-Net cũng có khả năng thay đổi động lượng tính toán cho mỗi output được sinh ra; do đó, nó cũng có thể được xem là một mô hình có thể phân bổ động latent test-time compute. Ngoài ra, vì động lực của H-Net là xây dựng một cách đệ quy các trừu tượng bậc cao hơn, chúng tôi giả thuyết rằng nó sẽ hiệu quả hơn khi làm một mô hình suy luận hoạt động trên chính các khái niệm mà nó học được thay vì trên các token đầu vào tùy ý.

**Sparsity.** H-Net có thể được xem là một dạng dynamic sparsity hoặc conditional computation, và có liên hệ với các khái niệm như mixture-of-experts (MoE) [MoE; Original-MoE] và mixture-of-depths [Mixture-of-Depths]. Chúng tôi đã chỉ ra rằng ở mức byte, DC hiệu quả hơn nhiều so với MoE khi kiểm soát cùng số tham số và lượng tính toán (Hình 10), và để lại việc làm rõ thêm các mối liên hệ và so sánh cho công việc tương lai. Chúng tôi cũng lưu ý rằng H-Net có thể được xem là trực giao với MoE, vốn có thể được áp dụng để làm thưa (sparsify) bất kỳ layer MLP nào bên trong một H-Net.

**Scale (Quy mô).** Các mô hình lớn nhất trong bài báo này được khớp FLOPs (FLOP-matched) tương đương với một Transformer 1.3B tham số. Mặc dù chúng tôi tin rằng điều này cung cấp đủ bằng chứng về tính hiệu quả của cách tiếp cận này, việc kiểm chứng H-Net ở các kích thước mô hình lớn hơn như 3B, 7B và hơn nữa vẫn còn bỏ ngỏ. Chúng tôi lưu ý rằng dù không quan sát thấy sự bất ổn định nào ở các kích thước mô hình của chúng tôi, độ phức tạp tăng thêm của H-Net và những khó khăn vốn có của việc học end-to-end các bài toán lựa chọn rời rạc có thể đòi hỏi việc nghiên cứu nghiêm túc hơn về các thách thức ổn định tiềm tàng ở quy mô lớn hơn.

**Scaling Laws.** Ước lượng một cách chính thức hành vi scaling của một mô hình đòi hỏi tính các hệ số scaling law bằng cách quét qua một dải rộng các kích thước mô hình và ngân sách tính toán (compute horizon) [Kaplan2020; Chinchilla]. Chúng tôi không theo đuổi cách tiếp cận chính thức này trong bài báo do hạn chế về tài nguyên.

Thay vào đó, chúng tôi sử dụng một heuristic đơn giản hơn cho hành vi scaling của các mô hình, ít nhất là theo dữ liệu. Chúng tôi lưu ý rằng

- về cơ bản tất cả các mô hình hiện đại đều nằm trong chế độ "overtrained" (so với các scaling law chính thức) do các cân nhắc về inference khi triển khai [Llama2]; và
- các mô hình overtrained này thường dùng các scheduler hiện đại có những giai đoạn learning rate không đổi kéo dài [WSD; DeepSeek-V3].

Do đó, chúng tôi quyết định dùng loss của các mô hình trong giai đoạn learning rate không đổi làm đại lượng thay thế (proxy) cho tốc độ cải thiện của chúng theo dữ liệu. Chúng tôi tin rằng cách này vẫn cung cấp hiểu biết hữu ích về hành vi scaling, và một phân tích chuyên sâu hơn về scaling law chính thức vẫn là một chủ đề quan trọng cho công việc tương lai.

**BPB Calculation (Cách tính BPB).** Với các mô hình baseline tokenize bằng BPE trong toàn bộ công trình này, chúng tôi sử dụng cách tính bits-per-byte (BPB) tiêu chuẩn, đơn giản là chia lại tỉ lệ negative log-likelihood (hay log perplexity) theo số byte trung bình trên mỗi token [pile; MambaByte; SpaceByte]. Tuy nhiên, nói một cách chặt chẽ thì đây không phải là một ước lượng BPB đúng cho các mô hình dùng tokenizer, vì nó giả định rằng xác suất mô hình xuất ra một chuỗi ký tự bằng xác suất mô hình xuất ra phép tokenization tham lam (greedy tokenization) của chuỗi đó.

Tùy vào cách mô hình được huấn luyện, mô hình có thể xuất ra các chuỗi tokenization khác với xác suất khác không. Số lượng các chuỗi này là hàm mũ, nên việc tính BPB chính xác là bất khả thi về mặt tính toán; tuy nhiên, một công trình đồng thời [vieira2024language] cho thấy cách tính BPB tiêu chuẩn quả thật ước lượng BPB cao hơn thực tế. Do chi phí tính toán lớn của việc ước lượng BPB thực, chúng tôi chỉ cung cấp giá trị tiêu chuẩn (không chính xác); dù vậy, hiệu năng vượt trội của H-Net trên các tác vụ downstream cung cấp bằng chứng hỗ trợ rằng nó scale tốt hơn các mô hình BPE.

## 5 Conclusion (Kết luận)

Những bước tiến lớn trong deep learning đến từ các đổi mới kiến trúc mạnh mẽ cho phép các đặc trưng trước đây phải thiết kế thủ công được học từ dữ liệu, từ CNN học các đặc trưng thị giác [AlexNet] đến Transformer khám phá các mẫu hình ngôn ngữ [Transformer]. **H-Net** tương tự mở ra khả năng loại bỏ thêm một lớp tiền xử lý nữa, chẳng hạn tokenizer, và thay vào đó học chúng end-to-end. Khả năng này đến từ một tập hợp các kỹ thuật mới mà chúng tôi giới thiệu, phối hợp với nhau để tạo thành cơ chế **dynamic chunking**, có khả năng học các chiến lược phân đoạn rời rạc phụ thuộc vào nội dung và ngữ cảnh thông qua tối ưu hóa dựa trên gradient tiêu chuẩn. Một H-Net byte-level với một stage duy nhất đã vượt qua hiệu năng của các language model tiêu chuẩn dùng tokenizer, và các H-Net đệ quy với nhiều stage dynamic chunking còn cải thiện thêm khả năng scaling của nó. H-Net khắc phục đáng kể các vấn đề của tokenizer, thể hiện hiệu năng rất mạnh trên nhiều ngôn ngữ khác nhau và các modality tương tự ngôn ngữ, và rộng hơn có thể đóng vai trò backbone cho các foundation model tổng quát *học nhiều hơn* với *ít xử lý hơn*.

## Acknowledgements (Lời cảm ơn)

Chúng tôi cảm ơn Nimit Sohoni, Eli Pugh, Justin Liu, Karan Goel, Arjun Desai và Brandon Yang vì những góp ý và sự hỗ trợ trong suốt dự án. Chúng tôi cảm ơn Tri Dao vì những góp ý về các ý tưởng và các bản thảo trước đó. Chúng tôi cảm ơn Aakash Lahoti, Aviv Bick và Kevin Li vì những góp ý và thảo luận.

## Appendix A: Related Work (Phụ lục A: Các công trình liên quan)

Thách thức căn bản trong việc biến đổi dữ liệu tuần tự thô thành các biểu diễn hiệu quả về mặt tính toán xuất hiện trong nhiều lĩnh vực thông qua các quá trình chunking ngầm. Trong language modeling, thách thức này được giải quyết bằng tokenization sử dụng các vocabulary tĩnh được xây dựng từ các thuật toán dựa trên tần suất như Byte-Pair Encoding (BPE) [BPE] trong các mô hình GPT [GPT2; GPT3] và SentencePiece [SentencePiece] trong các kiến trúc Llama [Llama2; Llama3]. Thị giác máy tính giải quyết các thách thức tương tự thông qua các phép spatial pooling [U-Net] gộp các pixel lân cận thành các biểu diễn có ý nghĩa.

Mặc dù đạt hiệu năng thực nghiệm mạnh, ai cũng biết rằng các cách tiếp cận tokenization truyền thống trong language model mắc phải những hạn chế căn bản làm giới hạn năng lực của mô hình. Vocabulary cố định thể hiện thiên lệch về phía các ngôn ngữ nhiều tài nguyên, tỏ ra mong manh khi xử lý các đầu vào adversarial, và cho hiệu năng thấp hơn trên các tác vụ ở mức ký tự [petrov2023language; ahia2023all; belinkov2017synthetic; Adv-BERT; ByT5]. Những hạn chế này bắt nguồn từ bản chất tĩnh của các vocabulary định nghĩa trước, vốn không thể điều chỉnh chiến lược chunking theo nội dung hay ngữ cảnh của đầu vào.

Để giải quyết các ràng buộc này, các phương pháp *tokenizer-free* (không dùng tokenizer) đã xuất hiện nhằm tránh phụ thuộc vào các vocabulary định nghĩa trước.

- Trong Mục A.1, chúng tôi thảo luận các công trình trước liên quan trực tiếp nhất về các mô hình chuỗi autoregressive, mở rộng phần tổng quan từ Mục 1.
- Trong Mục A.2, chúng tôi thảo luận các mô hình non-autoregressive. Chúng tôi lưu ý rằng về cơ bản mọi kiến trúc autoregressive đều có thể được chuyển thành kiến trúc non-autoregressive (bao gồm cả H-Net mà chúng tôi đề xuất), và ngược lại, điều này mở ra các hướng mở rộng khả dĩ của H-Net trong tương lai. Tuy nhiên, chúng tôi vẫn đưa ra sự phân định này vì nó đánh dấu một khác biệt quan trọng về động lực, ảnh hưởng đến các cân nhắc thiết kế và các đánh giá downstream.
- Mục A.3 đề cập đến các công trình khác liên quan đến tokenization trong các modality không phải ngôn ngữ.

Chúng tôi tóm tắt phần thảo luận về các kiến trúc tokenizer-free trong Bảng 5.

*Bảng 5: **Các kiến trúc liên quan.** So sánh các kiến trúc liên quan, đặc biệt là những kiến trúc tập trung vào modeling ở mức byte. H-Net là kiến trúc đầu tiên cho phép các phân cấp động, nhiều stage. Thảo luận mở rộng được trình bày trong Phụ lục A.*

| Class (Lớp) | Autoregressive | Chunking Mechanism (Cơ chế chunking) | Multi-stage Hierarchy (Phân cấp nhiều stage) | Example Architectures (Kiến trúc ví dụ) |
|---|---|---|---|---|
| Isotropic | ✗ | --- | --- | ByT5 |
| | ✓ | --- | --- | MambaByte |
| Hierarchical (static) | ✗ | $k$-width pooling | ✓ | Funnel-Transformer |
| | | | | Canine |
| | | | | Charformer |
| | ✓ | $k$-width pooling | ✓ | Hourglass Transformer |
| | | | | SaShiMi |
| | | | | MegaByte |
| | | | | Block Transformer |
| | | | | MBLM |
| | | | | AU-Net 3 |
| Hierarchical (external) | ✗ | delimiters | ✗ | eByte |
| | | | | WSF |
| | ✓ | delimiters | ✗ | DPT (Whitespaces) |
| | | | | SpaceByte |
| | | | | AU-Net 2 |
| | | entropy | ✗ | DPT (Entropy) |
| | | | | BLT |
| Hierarchical (dynamic) | ✓ | soft matching | ✗ | MANTa |
| | | soft gating | ✗ | MrT5 |
| | | stochastic reparameterization | ✗ | DPT (Gumbel) |
| **Hierarchical (dynamic)** | ✓ | **dynamic chunking** | ✓ | **H-Net** |

### A.1 Autoregressive Tokenizer-free Architectures (Các kiến trúc tokenizer-free autoregressive)

Như đã phác thảo trong Mục 1, các công trình trước về tokenizer autoregressive cho các kiến trúc có thể được chia thành bốn nhóm:

1. Các kiến trúc *isotropic* không phân cấp.
2. Các kiến trúc phân cấp với chiến lược chunking *tĩnh* (static), trong đó ranh giới chunk không phụ thuộc vào nội dung (thường là một biến thể nào đó của pooling với độ rộng cố định).
3. Các kiến trúc phân cấp với chiến lược chunking *bên ngoài* (external), trong đó ranh giới chunk được cung cấp bởi một hàm hoặc module bên ngoài.
4. Các kiến trúc phân cấp với chiến lược chunking *động* (dynamic), trong đó ranh giới chunk phụ thuộc vào nội dung và được học end-to-end.

#### A.1.1 Isotropic Architectures (Các kiến trúc isotropic)

Cách tiếp cận trực tiếp nhất để mô hình hóa ngôn ngữ với tokenizer là đơn giản mô hình hóa các chuỗi byte thô bằng một kiến trúc mô hình chuỗi tiêu chuẩn. Vì cách tiếp cận ngây thơ này gặp thách thức tính toán trên các chuỗi dài, MambaByte [MambaByte] đề xuất dùng một state space model nhờ hiệu quả thời gian tuyến tính của nó. Chúng tôi cũng tương tự sử dụng các layer Mamba(-2) [Mamba2] trong các stage bên ngoài của một H-Net. Đáng chú ý, thông qua các ablation toàn diện, chúng tôi chỉ ra rằng Mamba không chỉ hiệu quả hơn mà còn tốt hơn trong việc mô hình hóa dữ liệu độ phân giải cao như các ký tự văn bản và các cặp base DNA.

#### A.1.2 Static Chunking (Chunking tĩnh)

Để giảm độ dài chuỗi, một số cách tiếp cận downsample chuỗi đầu vào theo kiểu phân cấp. Các phương pháp đơn giản nhất hoạt động độc lập với ngữ cảnh đầu vào, phân chia chuỗi theo các khoảng có kích thước cố định. Có thể dùng nhiều chiến lược để gộp một cửa sổ độ rộng $k$, bao gồm downsampling trực tiếp, average pooling, các phép biến đổi tuyến tính trộn thông tin trong chunk, convolution, v.v.; chúng tôi gộp chung tất cả những phép này dưới tên các phép *pooling*.

Hourglass Transformer [HourglassTransformer] và MegaByte [MegaByte] là những ví dụ tiêu biểu cho chiến lược này. Các biến thể gần đây khác bao gồm Block Transformer [ho2024block] và Multiscale Byte Language Model (MBLM) [egli2025multiscale], vốn sử dụng các kiến trúc chunking tĩnh nhiều stage tương tự. Đồng thời với H-Net, MBLM cũng đề xuất dùng các layer Mamba trong các stage bên ngoài.

Các cách tiếp cận này có điểm tương đồng về mặt khái niệm với các phép spatial pooling trong các mô hình thị giác, vốn giảm độ phân giải thông qua việc gộp theo cửa sổ cố định [AlexNet; ResNet]. Mặc dù các phương pháp không phụ thuộc nội dung này có cài đặt đơn giản và hiệu quả, chúng gặp một hạn chế cố hữu: chúng không phản ánh các ranh giới ngữ nghĩa tự nhiên trong dữ liệu. Chunking với kích thước cố định chắc chắn tạo ra những phân tách tùy ý có thể cắt ngang các đơn vị có nghĩa như từ, hình vị (morpheme) hay cụm từ, qua đó giới hạn khả năng biểu đạt của mô hình.

Lớp mô hình này cũng có thể được gọi là "autoregressive U-Net", đặc trưng bởi kiến trúc đa tỉ lệ U-Net [U-Net] với các cân nhắc bổ sung để duy trì tính nhân quả (causality). Trước những mô hình này, các mô hình S4 và SaShiMi [S4; SaShiMi] đã sử dụng thành công cùng kiến trúc này trong các modality thị giác và âm thanh, nơi downsampling theo cửa sổ cố định thể hiện inductive bias phù hợp hơn so với ngôn ngữ. Cụ thể, SaShiMi hoạt động trên các đầu vào âm thanh được lượng tử hóa 8-bit, do đó cũng là một dạng modeling ở mức byte có sử dụng BPB làm thước đo.

#### A.1.3 External Chunking (Chunking bên ngoài)

Một cải tiến cho các kiến trúc phân cấp với downsampling tĩnh là sử dụng các chiến lược chunking có nhận thức về nội dung (content-aware), cố gắng xác định các ranh giới token tự nhiên dựa trên các thuộc tính ngữ nghĩa hoặc thống kê của dữ liệu đầu vào. Một số mô hình gần đây đề xuất dùng các ranh giới do một module bên ngoài cung cấp, với hai biến thể chính.

**Delimiter-based methods (Các phương pháp dựa trên delimiter).** Cách tiếp cận content-aware trực quan nhất là phân đoạn theo các ranh giới cú pháp bề mặt, thường có thể được cài đặt bằng các quy tắc đơn giản hoặc biểu thức chính quy (regular expression).

Dynamic Pooling Transformer (DPT) [DPT] đề xuất một biến thể phân đoạn trên các ký tự khoảng trắng, về thực chất biến mỗi từ thành một token riêng. SpaceByte [SpaceByte] mở rộng điều này sang các delimiter "giống dấu cách" (*ví dụ,* `/`, `]`, `:`) như những tín hiệu ranh giới tự nhiên. Cách tiếp cận này mang lại chunking có ý nghĩa ngữ nghĩa cho các ngôn ngữ có dấu phân tách từ rõ ràng như văn bản tiếng Anh và code.

Tuy nhiên, các phương pháp dựa trên delimiter không thể dùng cho các đầu vào thiếu dấu phân tách rõ ràng (ví dụ nhiều ngôn ngữ ngoài châu Âu, hoặc các modality khác như DNA). Ngoài ra, các cách tiếp cận này không thể mở rộng sang chunking phân cấp nhiều mức do sự mơ hồ trong việc định nghĩa các delimiter tự nhiên ở các mức ngữ nghĩa cao hơn. AU-Net [AUNet] là một công trình đồng thời bổ sung cho SpaceByte thêm các stage phân cấp sử dụng chunking độ rộng cố định. Cụ thể, AU-Net 2 là SpaceByte với một số chỉnh sửa kiến trúc nhỏ, trong khi AU-Net 3 (và AU-Net 4) thêm các mức phân cấp bổ sung với downsampling độ rộng 2.

Trong công trình này, chúng tôi chỉ ra rằng chiến lược chunking theo delimiter của SpaceByte có thể là một baseline rất mạnh trên các ngôn ngữ phù hợp -- cạnh tranh ngang hoặc vượt trội các tokenizer truyền thống trên tiếng Anh và code -- khi được bổ sung một số kỹ thuật bổ trợ của H-Net (Mục 3.1, Mục 3.3, Hình 5, Hình 9).

**Entropy-based methods (Các phương pháp dựa trên entropy).** Một cách tiếp cận khác để tránh sự phụ thuộc vào delimiter là dùng conditional entropy autoregressive làm heuristic để xác định các ranh giới ngữ nghĩa. Cách này lần đầu được đề xuất bởi Dynamic Pooling Transformer (DPT) [DPT], vốn phát hiện các đỉnh entropy (entropy spike) có tương quan với các chuyển tiếp ngữ nghĩa. Byte Latent Transformer (BLT) [BLT] gần đây sử dụng các ngưỡng entropy được tính bởi một mô hình pre-trained riêng biệt để xác định ranh giới chunking.

Mặc dù cho thấy triển vọng, các cách tiếp cận dựa trên entropy này gặp một số hạn chế thực tế. Thứ nhất, chúng đòi hỏi tinh chỉnh hyperparameter đặc thù cho từng miền một cách công phu để thiết lập các ngưỡng entropy thích hợp, làm giảm khả năng áp dụng tổng quát. Thứ hai, chúng vẫn tụt lại về hiệu năng; ví dụ, BLT cần thêm 3B tham số (ở quy mô 8B) chỉ dành cho multi-gram hash embedding để bắt kịp các baseline Transformer BPE. Cuối cùng, các phương pháp này cũng không thể mở rộng theo phân cấp vì việc tính cross-entropy loss đòi hỏi truy cập các vocabulary đích, vốn không có sẵn cho các biểu diễn ẩn trung gian trong các kiến trúc nhiều stage.

Trong công trình này, chúng tôi không so sánh với BLT vì độ phức tạp của nó: (i) cần huấn luyện một language model phụ trợ để cung cấp các conditional entropy autoregressive làm đại lượng thay thế, (ii) chuyển nó thành một neural tokenizer bên ngoài thông qua việc tinh chỉnh các heuristic entropy, (iii) sử dụng hash embedding, vốn có thể được xem là một thành phần kiến trúc trực giao và cũng có thể được tích hợp vào H-Net nếu muốn.

Thay vào đó, chúng tôi so sánh với SpaceByte (và các phiên bản SpaceByte mạnh hơn của riêng chúng tôi), mà chúng tôi tin là đại diện cho họ phương pháp external chunking và cạnh tranh được với chiến lược chunking dựa trên entropy của BLT (đối với các thí nghiệm chính của chúng tôi như trên dữ liệu tiếng Anh).

#### A.1.4 Dynamic Chunking

Kiến trúc tokenizer-free lý tưởng sẽ tích hợp một *phương pháp dynamic chunking*, cố gắng học các chiến lược phân đoạn tối ưu trực tiếp từ dữ liệu thông qua tối ưu hóa dựa trên gradient. Một phương pháp như vậy sẽ được tối ưu đồng thời cùng với các mạng bên ngoài (độ phân giải mịn) và bên trong (độ phân giải thô), và có khả năng tạo ra các ranh giới có nhận thức về *nội dung* và *ngữ cảnh*.

Công trình trước duy nhất mà chúng tôi biết đã thử một phương pháp dynamic chunking thực sự là (một biến thể của) Dynamic Pooling Transformer (DPT) [DPT], vốn tích hợp các cơ chế khám phá ngẫu nhiên sử dụng nhiễu Gumbel [GumbelSoftmax; maddison2017concrete] để cho phép lựa chọn ranh giới khả vi trong quá trình huấn luyện. Mặc dù linh hoạt về mặt lý thuyết, các phương pháp có thể huấn luyện này gặp phải những thách thức nghiêm trọng. Quá trình khám phá ngẫu nhiên đòi hỏi tinh chỉnh cẩn thận độ lớn của nhiễu và tạo ra các gradient có phương sai cao làm mất ổn định quá trình huấn luyện, khiến việc scale lên các kích thước mô hình lớn hơn trở nên khó khăn.

Trên thực tế, biến thể end-to-end (stochastic reparameterization) của DPT cho kết quả kém hơn các biến thể external chunking (đặt ranh giới tại các đỉnh entropy hoặc khoảng trắng) [DPT], cho thấy độ khó của bài toán này. Hơn nữa, sự bất ổn định khi huấn luyện đã ngăn DPT mở rộng sang nhiều stage phân cấp, giới hạn các phương pháp này ở chunking một stage.

Chúng tôi cũng nêu thêm các chỉnh sửa kiến trúc đơn giản của DPT nhằm cải thiện inference [fleshman2023toucan] hoặc khả năng đa ngôn ngữ [MAGNET]. Những kỹ thuật như vậy cũng có thể dễ dàng được áp dụng cho H-Net trong công việc tương lai.

### A.2 Non-Autoregressive Tokenizer-free Architectures (Các kiến trúc tokenizer-free non-autoregressive)

Mỗi lớp kiến trúc autoregressive từ Mục A.1 cũng có các biến thể non-autoregressive tương ứng. Mặc dù những biến thể này thường có các nguyên tắc thiết kế tương tự, chúng cũng được thúc đẩy bởi các tác vụ, bối cảnh và cân nhắc thiết kế khác (ví dụ không đánh giá trên pretraining autoregressive quy mô lớn), do đó có thể khó so sánh trực tiếp với các mô hình autoregressive. Chúng tôi đưa chúng vào để cung cấp bối cảnh và cho đầy đủ.

**Isotropic.** ByT5 [ByT5] mô hình hóa trực tiếp các byte bằng một kiến trúc encoder-decoder hai chiều (bidirectional), cho thấy hiệu năng cải thiện với các mô hình nhỏ (vì nhiều năng lực hơn được chuyển vào tham số mô hình thay vì vào vocabulary embedding) và trên các tác vụ nhạy cảm với chính tả.

**Hierarchical (Static).** Funnel-Transformer [dai2020funnel] là một kiến trúc ban đầu sử dụng kiến trúc giống U-Net cho ngôn ngữ, tập trung vào bối cảnh non-causal. Canine [Canine] đề xuất một mô hình phân cấp với downsampling tĩnh dựa trên convolution; phương pháp của họ cũng nhắm tới các language model non-autoregressive.

Charformer [CharFormer] trình bày phương pháp gradient-based subword tokenization (GBST), pool chuỗi đầu vào ở các độ phân giải khác nhau, tạo ra một ensemble ngầm của các mô hình phân cấp. Nó cho thấy sự đánh đổi giữa hiệu quả và hiệu năng tốt hơn so với các mô hình dùng một độ phân giải downsample duy nhất.

Chúng tôi lưu ý rằng các phương pháp này cũng có thể được bổ sung giám sát ngầm từ các tokenizer bên ngoài; ví dụ, Canine đề xuất một biến thể sử dụng subword token trong *hàm mục tiêu* (thông qua việc mask các subword trong mục tiêu masked language modeling), nhưng không cần tokenizer ở thời điểm inference. Chúng tôi cũng lưu ý rằng các kỹ thuật như vậy là đặc thù cho các mô hình non-autoregressive, vì chúng cho phép thay đổi mục tiêu mô hình hóa.

**Hierarchical (External).** [thawani2023learn] đề xuất phương pháp eByte, tương tự MegaByte nhưng chunk theo dấu cách với CLS-token pooling dựa trên Transformer, và thiếu residual stream ở mức byte vốn cho phép modeling autoregressive. Word-based self-attention fusion (WSF) [sreedhar2023local] đề xuất một chiến lược pooling tương tự cho các encoder language model.

**Hierarchical (Dynamic).** MANTa [godey2022manta] giới thiệu một phương pháp end-to-end dự đoán ranh giới phân đoạn và pool các byte thành các khối sử dụng một mục tiêu matching. MrT5 [kallinimrt5] là một phương pháp gần đây cải tiến ByT5 với một cơ chế gating cho phép gộp token động (dynamic token-merging) một cách tường minh ở thời điểm inference, giảm độ dài chuỗi tới 80%.

### A.3 Other Tokenization-related Work (Các công trình khác liên quan đến tokenization)

**Tokenizers for Other Modalities (Tokenizer cho các modality khác).** Mặc dù các pipeline thị giác máy tính không dùng tokenizer như BPE theo cùng cách với language model, chúng thường xuyên cần chuyển dữ liệu tri giác thô (ảnh và video) thành các chuỗi biểu diễn ngắn hơn. Một cách tiếp cận là bước patchification đơn giản được giới thiệu lần đầu bởi Vision Transformer (ViT) [ViT]. Tuy nhiên, ảnh, video và âm thanh có thể có lượng nội dung ngữ nghĩa khác nhau và mức dư thừa không đồng đều. Một số cách tiếp cận gần đây hơn cố gắng tạo ra các tokenization có độ dài thay đổi, thích ứng với lượng thông tin của dữ liệu, đóng vai trò giống với tokenization trong language model hơn. Điều này có thể được thực hiện trong không gian ẩn của một autoencoder [TiTok; ALIT] hoặc thông qua gộp token tường minh (hay "run length encoding") bằng các heuristic [ToMe; RLT]. Trong miền âm thanh, SlowAE [SlowAE] đề xuất một autoencoder kết hợp với modeling autoregressive để tìm các ranh giới phân đoạn ngữ nghĩa, ở mức tổng quát giống với cách tiếp cận của H-Net.

FAST [lin2025autoregressive] giới thiệu một tokenizer cho robotics, tokenize các hành động điều khiển liên tục bằng cách kết hợp Discrete Cosine Transform (DCT) với BPE.

**Vocabulary Scaling.** Trong khi các scaling law cho language model nhìn chung giữ cố định tokenizer [ScalingLaw; Chinchilla; Llama3], các công trình gần đây đã chỉ ra rằng tokenizer cũng làm biến dạng scaling law, thậm chí còn nhiều hơn các thay đổi kiến trúc mô hình [mayilvahanan2025llms]. [tao2024scaling] và [huang2025over] chỉ ra trực tiếp rằng việc scale vocabulary của một LLM cùng với phần còn lại của tham số mô hình là tối ưu hơn.

Trong H-Net, vốn được thiết kế để hoạt động trên dữ liệu thô có độ phân giải cao hơn, vocabulary thực tế có thể được giữ ở mức tối thiểu, nhưng cơ chế chunking có thể được xem như một "tokenizer" ngầm với vocabulary vô hạn. Khi H-Net scale về kích thước, người ta kỳ vọng có thể thêm nhiều mức phân cấp hơn (tăng kích thước chunk hiệu dụng), hoặc trực tiếp tăng kích thước chunk để tận dụng tham số hiệu quả hơn. Điều này giống với ý tưởng tăng kích thước vocabulary trong các mô hình dùng tokenizer (vốn nhìn chung sẽ làm tăng độ dài trung bình của token).

SuperBPE [liu2025superbpe] cho thấy việc cho phép các token trong vocabulary vượt qua ranh giới khoảng trắng cũng có thể cải thiện hiệu năng. Điều này liên quan đến động lực của H-Net về chunking ở mức cao hơn, gộp các từ thành cụm từ; về mặt thực nghiệm, Hình 4 cho thấy H-Net 2-stage tìm ra các nhóm nhiều từ có ý nghĩa ngữ nghĩa ở stage bên trong.

**Cross-Tokenizer Transfer.** [minixhofer2024zero] và [minixhofer2025universal] giải quyết bài toán *tokenizer transfer*, tức là điều chỉnh mô hình giữa các tokenizer khác nhau (ví dụ để dùng xuyên ngôn ngữ hoặc xuyên modality, hoặc cho knowledge distillation).

**Other Effects of Tokenization (Các tác động khác của tokenization).** [lee2024digitstodecisions] thảo luận các tác động của tokenization lên khả năng số học trong LLM, ví dụ so sánh hiệu năng của tokenization từ trái sang phải với từ phải sang trái. [hayase2024data] chỉ ra rằng việc xem xét vocabulary của một tokenizer BPE làm rò rỉ thông tin về hỗn hợp dữ liệu (data mix) mà nó được huấn luyện trên đó.

**Tokenization Theory (Lý thuyết tokenization).** [schmidt2024tokenization] đã kiểm tra giả thuyết rằng vai trò chính của tokenization là thu ngắn độ dài chuỗi đầu vào. Họ phát minh một tokenizer mới có tỉ lệ nén còn cao hơn BPE (thực ra, họ giữ nguyên vocabulary nhưng chỉ tìm các cách phân đoạn khác được nén nhiều hơn) nhưng lại dẫn đến các language model kém hơn, cung cấp bằng chứng chống lại giả thuyết đó.

[rajaraman2024analysis] chỉ ra rằng với một số phân phối dữ liệu nhất định, việc áp dụng tokenization làm thay đổi về chất những gì Transformer có thể học được.

[phan2024exact] và [vieira2024language] đề xuất nhiều thuật toán khác nhau để chuyển một language model trên token thành một language model trên ký tự hoặc byte. Điều này giúp giảm bớt một số hạn chế của tokenizer như vấn đề "prompt boundary", cho phép so sánh các LLM khác nhau dùng các tokenizer khác nhau, và đơn giản là cho ra các ước lượng tốt hơn về khả năng nén thực sự của một language model (đo bằng bits-per-byte). Tuy nhiên, các thuật toán như vậy phức tạp và tốn kém, và so với các mô hình byte-level trực tiếp, chúng không thực tế để dùng trong quá trình decoding khi inference (lấy mẫu autoregressive lặp lại).


## Appendix B: FLOPs Computation (Phụ lục B: Tính FLOPs)

Về cơ bản chúng tôi làm theo [Chinchilla], với hai điểm cập nhật nhỏ trong cách tính: (1) bổ sung phần tính toán cho Mamba-2 [Mamba2], và (2) sửa phần tính toán trong các MLP block vì chúng tôi dùng kiến trúc Transformer++ gần đây.
Giả sử query, key và value đều dùng chung $\text{num\_heads}$ và $\text{head\_dim}$, chúng tôi tính FLOPs của forward pass như sau:

- **Embeddings:** $2 \times \text{seq\_len} \times \text{vocab\_size} \times \text{d\_model}$
- **Attention:**
    - **$QKV$ projections:** $2 \times 3 \times \text{seq\_len} \times \text{d\_model} \times (\text{num\_heads} \times \text{head\_dim})$
    - **Attention Logit Calculation (tính attention logit):** $2 \times \text{seq\_len} \times \text{seq\_len} \times (\text{num\_heads} \times \text{head\_dim})$
    - **Attention Score Softmax:** $3 \times \text{num\_heads} \times \text{seq\_len} \times \text{seq\_len}$
    - **Score @ Query:** $2 \times \text{seq\_len} \times \text{seq\_len} \times (\text{num\_heads} \times \text{head\_dim})$
    - **Output projection:** $2 \times \text{seq\_len} \times (\text{num\_heads} \times \text{head\_dim}) \times \text{d\_model}$
- **Mamba-2:**
    - **$XZ$ projections:** $2 \times \text{seq\_len} \times \text{d\_model} \times (2 \times \text{expand} \times \text{d\_model})$
    - **$BC \Delta t$ projections:** $2 \times \text{seq\_len} \times \text{d\_model} \times (2 \times \text{d\_state} + \text{num\_heads})$
    - **SSD:** $2 \times 3 \times \text{seq\_len} \times (\text{expand} \times \text{d\_model}) \times \text{d\_state}$
    - **Depthwise Convolution:** $2 \times \text{seq\_len} \times \text{d\_model} \times \text{window\_size}$
    - **Gating:** $5 \times \text{seq\_len} \times \text{d\_model}$
    - **Output projection:** $2 \times \text{seq\_len} \times \text{d\_model} \times \text{d\_model}$
- **Gated MLP:**
    - **In, Gate, Out projections:** $2 \times \text{seq\_len} \times (3 \times \text{d\_model} \times \text{ffw\_size})$
    - **Gating:** $5 \times \text{seq\_len} \times \text{d\_model}$
- **Logit Prediction Head:** $2 \times \text{seq\_len} \times \text{vocab\_size} \times \text{d\_model}$

Chúng tôi giả định backward pass tốn gấp đôi FLOPs của forward pass.

## Appendix C: Learning Rate Modulation (Phụ lục C: Điều biến learning rate)

Như đã thảo luận ở Mục 2.3, chúng tôi dùng learning rate được điều biến (modulated) cho từng stage bằng cách nhân một hệ số vô hướng $\lambda^s$ với learning rate cơ sở.
Theo thực nghiệm, chúng tôi thấy một bộ hệ số nhân hợp lý (*ví dụ,* $\lambda^0=2.0, \lambda^1=1.5, \lambda^2=1.0$) nhìn chung hoạt động tốt.
Để có kết quả thực nghiệm có hệ thống hơn trên các cấu hình kiến trúc khác nhau, chúng tôi làm theo các công trình trước và đặt learning rate tỉ lệ thuận với (1) căn bậc hai của batch size [malladi2022sdes; OLMo], và (2) nghịch đảo căn bậc hai của hidden dimension [Transformer; yang2020feature].
Cụ thể, không cần tinh chỉnh thủ công nhiều, chúng tôi định nghĩa $\lambda^s$ như sau:

$$
\lambda^s = \sqrt{N^\text{GPT} \cdot \dfrac{\prod_{i=s}^{S} N^i}{\prod_{i=0}^{S} N^i} \cdot \dfrac{D^\text{S}}{D^s}}, \qquad N^S = 1.0
$$

trong đó $N^\text{GPT}$ là số byte trung bình trên mỗi token của tập dữ liệu huấn luyện, bằng $4.6$ đối với GPT-2 tokenizer trên FineWeb-Edu.

Chúng tôi lưu ý rằng các nguyên tắc tối ưu hóa sự lan truyền tín hiệu (signal propagation) khi các siêu tham số của mạng nơ-ron thay đổi là một hướng nghiên cứu đang rất sôi động, và các hệ số scaling của chúng tôi chỉ là heuristic, nhiều khả năng còn có thể cải thiện được.

## Appendix D: Additional Experimental Setup Details (Phụ lục D: Chi tiết bổ sung về thiết lập thực nghiệm)

### D.1 Robustness Score

Chúng tôi giới thiệu một thước đo gọi là *robustness score* (điểm bền vững) để đo mức độ bền vững của hiệu năng mô hình trước các nhiễu loạn văn bản (textual perturbations), được định nghĩa cho HellaSwag như sau:

$$
\text{robustness score} \coloneqq 100 \cdot \dfrac{\text{perturbed accuracy} - 0.25}{\max(\text{unperturbed accuracy} - 0.25, 0)}.
$$

Điểm này đo tỉ lệ phần trăm hiệu năng ban đầu (khi không bị nhiễu loạn) mà mô hình giữ được trong thiết lập bị nhiễu loạn. Chúng tôi trừ đi $0.25$ vì HellaSwag là bài trắc nghiệm với 4 lựa chọn, do đó một mô hình đạt $0.25$ trong thiết lập bị nhiễu loạn nên được xem là đã mất toàn bộ năng lực ban đầu.

## Appendix E: Additional Ablation Studies (Phụ lục E: Các ablation study bổ sung)

![Hình 11](fig/pooling.png)

![Hình 11](fig/abl_pool.png)

*Hình 11: **Các phương pháp nén trong chunking layer.** Default: phép Downsample của H-Net **(trái-a)**. Max/Mean: max pooling và mean pooling theo từng kênh (channel-wise) bên trong các boundary **(trái-b)**. XAttn: pooling bằng cross-attention bên trong các boundary **(trái-c)**. `+Res`: cộng residual của vector tại boundary vào đầu ra đã nén.*

### E.1 Different Downsampling Methods in the Chunking Layer (Các phương pháp downsampling khác nhau trong chunking layer)

Với các boundary được xác định động bởi boundary predictor, chúng tôi khảo sát nhiều chiến lược nén khác nhau trong chunking layer.
Chúng tôi so sánh phép Downsample mặc định của H-Net (xem Mục 2.2.1) với ba phương án thay thế (xem Hình 11-trái): max/mean pooling theo từng kênh và cross-attention, tất cả đều được áp dụng lên các vector nằm trong cùng một boundary.
Mặc dù thiết kế đơn giản, phép nén mặc định trong H-Net cho hiệu năng ngang bằng các biến thể khác, như thể hiện ở Hình 11-phải.
Điều này cho thấy các lớp sequence mixing trong encoder được huấn luyện để ngầm nén ngữ cảnh cần thiết vào các vector tại boundary, mà không cần các cơ chế nén tường minh như pooling hay cross-attention.

### E.2 Details of Chinese and Code Experiments (Chi tiết các thí nghiệm trên tiếng Trung và code)

Trong Mục 3.2, chúng tôi đã phân tích hiệu năng của H-Net (2-stage) so với Transformer và H-Net (space) trên tiếng Trung và trên code, và nhận thấy H-Net (2-stage) có khả năng scaling vượt trội so với các kiến trúc khác.
Ở đây, chúng tôi mô tả thêm các chi tiết của thí nghiệm này.

Ngoài việc đo hành vi scaling, chúng tôi cũng đo khả năng nén bits-per-byte của các checkpoint cuối cùng.
Chúng tôi cũng đánh giá các mô hình tiếng Trung trên tập con tiếng Trung của XWinograd, một tác vụ hiểu ngôn ngữ tiếng Trung.
Về kiến trúc mô hình, chủ yếu chúng tôi giữ khớp các thiết lập từ GPT-3 *XL*, bao gồm $d_{\text{model}}$ và kiến trúc encoder/decoder cho các mô hình H-Net.
Tuy nhiên, chúng tôi điều chỉnh số lớp trong main network của mỗi mô hình để bù cho các tỉ lệ nén hơi khác nhau.
Cụ thể, các mô hình tiếng Trung dùng mục tiêu tổng FLOPs huấn luyện cao hơn một chút so với các mô hình ngôn ngữ ban đầu, trong khi các mô hình code dùng mục tiêu FLOPs thấp hơn.
Chi tiết đầy đủ về kiến trúc và kết quả cũng có trong Bảng 4.

### E.3 DNA Architecture Ablations (Các ablation về kiến trúc cho DNA)

H-Net (1-stage) với encoder M3T1 đạt hiệu quả dữ liệu (data efficiency) gấp $3.6\times$ so với một kiến trúc isotropic (Hình 6).
Như đã đề cập trong chú thích của Hình 6, chúng tôi nhận thấy encoder M3T1 vượt trội hơn encoder M4 thuần Mamba-2 (Hình 12).
Việc đặt một Transformer vào encoder network dường như không có ích đối với văn bản (Hình 8).
Do đó, có thể việc Transformer hữu ích ở đây là một kết quả đặc thù cho DNA.

Điều thú vị là đường cong loss của encoder M4 với main network thuần Mamba-2 kém ổn định hơn.
Sau đó chúng tôi cũng thử thay M15 trong main network bằng kiến trúc T1M13T1,
lấy cảm hứng từ phát hiện rằng các lớp Transformer xử lý tốt khi làm việc trực tiếp với đầu vào đã được nén (xem Hình 9).
Kiến trúc main network mới, có cơ sở nguyên tắc hơn này đã cải thiện độ ổn định đáng kể (Hình 12).

*Hình 12 (bảng): **Ablation về kiến trúc encoder trên HG38.** Việc chuyển kiến trúc encoder từ M3T1 sang M4 dẫn đến hiệu năng kém hơn ở mọi cấu hình, dù kết quả vẫn tốt hơn các mô hình isotropic (Hình 6). Transformer trong encoder network dường như không có ích đối với văn bản (Hình 8), gợi ý rằng phát hiện này có thể đặc thù theo modality.*

| Model | Architecture | Params. | Final ppl. ↓ |
|---|---|---|---|
| H-Net | M3T1+T15+M4 | 64M | 2.705 |
| H-Net | M3T1+M15+M4 | 66M | 2.697 |
| H-Net | M4+T15+M4 | 62M | 2.722 |
| H-Net | M4+M15+M4 | 64M | 2.706 |
| H-Net | M4+T1M13T1+M4 | 64M | 2.706 |

![Hình 12](fig/dna_m4.png)

*Hình 12: **Đường cong loss của encoder chỉ gồm Mamba-2** trong giai đoạn ổn định (stable phase) của quá trình huấn luyện. Mô hình thuần Mamba-2 kém ổn định hơn, với một loss spike. Thêm các lớp Transformer vào main network ở gần các module DC có thể giảm bớt sự bất ổn định. H-Net (1-stage, principled) tương ứng với kiến trúc main network T1M13T1.*

## Appendix F: Distilling Token-Level Models to Byte-Level (Phụ lục F: Distill mô hình mức token sang mức byte)

![Hình 13](fig/distill.png)

*Hình 13: **Chiến lược auxiliary loss để huấn luyện encoder** của một H-Net có main stage đã được pretrain. Để bắt chước hành vi của tokenizer + embedding layer của một mô hình ngôn ngữ đã pretrain, chúng tôi thêm giám sát (supervision) cho cả xác suất boundary của routing module lẫn các hidden state mà chúng tôi truyền vào main network. Các loss này khuyến khích encoder tokenize đúng một lần tại điểm bắt đầu của mỗi token, đồng thời truyền đúng embedding vào main network ở gần điểm bắt đầu của token, nhờ đó tận dụng tối đa khả năng dự đoán token tiếp theo (next-token prediction).*

*Bảng 6: **Distill Llama 3.2 3B sang một mô hình mức byte.** Average acc là trung bình của các benchmark được đo trong Bảng 2. H-Net giảm hiệu năng trên mọi benchmark so với mô hình teacher, điều này là dự kiến vì chúng tôi không thể tái tạo chính xác hành vi của mô hình gốc do tính phi nhân quả (non-causality) của các BPE token. Tuy nhiên, nó vẫn mạnh hơn nhiều so với một H-Net được huấn luyện từ đầu trên lượng dữ liệu nhỏ như vậy (189B byte).*

| Model | LMB. acc ↑ | Hella. acc\_n ↑ | PIQA acc ↑ | ARC-e acc ↑ | ARC-c acc\_n ↑ | Wino. acc ↑ | Open. acc\_n ↑ | Average acc ↑ | MMLU (5-shot) acc ↑ |
|---|---|---|---|---|---|---|---|---|---|
| Llama 3.2 3B (base) | 0.701 | 0.737 | 0.768 | 0.745 | 0.460 | 0.688 | 0.428 | 0.647 | 0.561 |
| Distilled H-Net (1-stage) | 0.634 | 0.702 | 0.761 | 0.721 | 0.433 | 0.665 | 0.414 | 0.617 | 0.519 |

Vai trò của các stage bên ngoài trong H-Net tương tự như vai trò của tokenizer, embedding module và LM head trong một mô hình ngôn ngữ truyền thống dựa trên BPE; gộp lại, các module này chuyển đổi qua lại giữa văn bản thô và một không gian embedding mà backbone của mô hình chính có thể xử lý.
Dựa trên sự tương đồng này, chúng tôi khảo sát xem liệu có thể chuyển trực tiếp một mô hình dùng BPE tokenization thành một H-Net mức byte hay không.
Để làm điều đó, chúng tôi huấn luyện một H-Net 1-stage với main network được đóng băng (frozen), khởi tạo từ backbone của Llama 3.2 3B (base).
H-Net của chúng tôi dùng 4 lớp Mamba-2 không có MLP cho cả encoder lẫn decoder, với hidden dimension $1536$.
Vì mô hình Llama có hidden dimension $3072$, chúng tôi thêm các MLP adapter với hidden dimension $8192$ sau bước chunking và ngay trước bước dechunking (tức là ngay trước và ngay sau khi đưa vào main stage).
Chúng tôi huấn luyện mô hình trong 90000 gradient step với sequence length $8192$ và batch size $256$, tổng cộng 189B byte.

**Aligning the encoder (Căn chỉnh encoder).** Khó khăn chính khi chuyển một mô hình đã tokenize thành mô hình mức byte là encoder và DC phải tạo ra các chunk mà mô hình đã tokenize có thể dùng để sinh ra đầu ra hữu ích.
Do đó, quá trình huấn luyện của chúng tôi (ngoài việc dùng loss dự đoán byte tiếp theo (next-byte prediction) tiêu chuẩn) bổ sung các loss sau (xem Hình 13 để có minh họa trực quan).

1. Một boundary-prediction loss dạng binary cross-entropy (với trọng số bằng với loss chính), tác động lên các xác suất của routing module và đặt mục tiêu để router đưa *điểm bắt đầu của mọi token thật* đi qua main network.
2. Một hidden state matching loss, khớp hidden state sau adapter với hidden state "đúng".
   Ở đây, nếu $\hat z_k$ là biểu diễn ẩn được đưa vào main network tại vị trí (byte) $t$, chúng tôi cố gắng khớp $z_k$ với embedding của token mà byte thứ $t$ thuộc về, *ngoại trừ* trường hợp byte thứ $t$ là byte đầu tiên của token chứa nó, khi đó chúng tôi khớp $z_t$ với embedding của token *trước đó*.
   Việc khớp embedding được thực hiện bằng L2 loss với trọng số 0.02.

Trong trường hợp lý tưởng khi cả hai loss đều bằng không, router sẽ gửi đúng byte đầu tiên của mỗi token vào main network với đúng embedding.
Khi đó main network sẽ thấy chính xác biểu diễn mà nó vẫn thấy khi dùng thiết lập tokenizer + embedding.
Trên thực tế, việc đưa cả hai loss về không là hoàn toàn không thể, như chúng tôi thảo luận dưới đây.
Tuy nhiên, chúng tôi vẫn thấy rằng boundary-prediction loss là then chốt để học được một phép khớp tốt, trong khi embedding-matching loss giúp tăng tốc huấn luyện nhưng không bắt buộc.
Thực tế, tăng trọng số của embedding-matching loss quá nhiều có thể làm hại language-modeling loss.

**Tokenization bias.** Chúng tôi không thể đưa tất cả các auxiliary loss về không vì dự đoán online các boundary của BPE là một tác vụ bất khả thi.
[phan2025exact] đặt ra thuật ngữ "tokenization bias" để chỉ thực tế rằng quá trình tokenization ngầm chứa thông tin về byte tiếp theo.
Ví dụ, Llama 3 tokenizer tokenize các chuỗi `_distill` và `_distinct` thành `[_dist, ill]` và `[_distinct]`.
Cách dùng thuật ngữ này trước đây nhằm chỉ ra rằng nếu một mô hình ngôn ngữ autoregressive được prompt bằng `_dist`, thì do bản chất của quá trình huấn luyện, nó sẽ không bao giờ hoàn thành bằng `inct` (đây thực ra là một khiếm khuyết của mọi mô hình dựa trên tokenization).

Tuy nhiên, với chúng tôi, tokenization bias hàm ý rằng chúng tôi không thể xác định chữ `i` trong `_disti` có phải là điểm bắt đầu của một từ mới hay không cho đến *sau khi* thấy ký tự tiếp theo.
Thực tế, vấn đề còn có thể tệ hơn -- hãy xét `_applicable` (thành `[_app, licable]`) và `_applicant` (thành `[_applicant]`): để xác định `l` có phải là điểm bắt đầu của một token hay không thì cần biết thêm cả hai byte tiếp theo.

Mặc dù H-Net có dùng main network, nó không thể khớp chính xác hành vi của mô hình đã tokenize ban đầu.
Thay vào đó, nó tìm ra những biểu diễn token hơi khác để dùng trong main stage.
Các công trình gần đây đã chỉ ra rằng các mô hình ngôn ngữ dựa trên token có thể xử lý các chuỗi tokenization khác với tokenization tham lam (greedy) "chuẩn tắc" (canonical) [vieira2024language], vì vậy có thể H-Net của chúng tôi đã tìm ra một biểu diễn thay thế khác mà mô hình pretrained có thể xử lý được.

**Remark (Nhận xét).** Có thể có người hỏi liệu mô hình distill của chúng tôi có đơn giản chỉ học cách tokenize theo dấu cách (space) hay không (vì dấu cách luôn là điểm bắt đầu của một token mới). Không phải vậy. Chỉ tokenize theo dấu cách sẽ cho độ chính xác dự đoán boundary dưới 95%; trong khi đó, mô hình distill của chúng tôi đạt độ chính xác dự đoán boundary trên 99.5%. Điều này gợi ý rằng H-Net thu được có khả năng nhận ra một số, nhưng không phải tất cả, các boundary subword.

**Results (Kết quả).** Kết quả của quy trình distillation của chúng tôi được trình bày ở Bảng 6.
H-Net có thể xấp xỉ khớp hiệu năng trên gần như tất cả các benchmark; nhìn chung, H-Net không thể tái tạo chính xác hành vi của mô hình đã tokenize, nên việc các benchmark hơi kém hơn là không bất ngờ.
Byte-Latent Transformer [BLT, Table 5] thực hiện một thí nghiệm tương tự, và họ thấy khoảng cách lớn hơn trên hầu hết các benchmark (đặc biệt là PiQA, Arc-Easy và Arc-Challenge) dù dùng lượng dữ liệu lớn hơn nhiều (220B *token* so với 189B *byte*);
có thể sự khác biệt về hiệu năng này là do một module BLT không thể được giám sát để căn chỉnh boundary theo cách mà DC end-to-end có thể.

![Hình 14](fig/one_stage_noisy.png)

*Hình 14: Trực quan hóa các vị trí boundary được H-Net (1-stage) xác định một cách động. Văn bản đầu vào bị nhiễu loạn sao cho một số khoảng trắng bị mất. H-Net phát hiện được ranh giới từ ngay cả khi chúng không được phân tách tường minh bằng khoảng trắng.*


