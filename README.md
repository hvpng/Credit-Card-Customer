# Dự đoán Khách hàng rời bỏ Thẻ Tín dụng

## 1. Mô tả Dự án (Project Description)
Dự án xây dựng mô hình Máy học dự báo khách hàng rời bỏ (Customer Churn) cho ngân hàng, được thực hiện hoàn toàn thủ công bằng thư viện Numpy (không sử dụng Pandas cho xử lý dữ liệu chính, không sử dụng Scikit-learn cho thuật toán cốt lõi).

## 2. Mục lục (Table of Contents)
- [Dự đoán Khách hàng rời bỏ Thẻ Tín dụng](#dự-đoán-khách-hàng-rời-bỏ-thẻ-tín-dụng)
  - [1. Mô tả Dự án (Project Description)](#1-mô-tả-dự-án-project-description)
  - [2. Mục lục (Table of Contents)](#2-mục-lục-table-of-contents)
  - [3. Giới thiệu (Introduction)](#3-giới-thiệu-introduction)
  - [4. Bộ dữ liệu (Dataset)](#4-bộ-dữ-liệu-dataset)
  - [5. Phương pháp thực hiện (Methodology)](#5-phương-pháp-thực-hiện-methodology)
    - [A. Quy trình tiền xử lý dữ liệu](#a-quy-trình-tiền-xử-lý-dữ-liệu)
    - [B. Mô hình hóa](#b-mô-hình-hóa)
  - [6. Cài đặt \& Thiết lập (Installation \& Setup)](#6-cài-đặt--thiết-lập-installation--setup)
    - [Yêu cầu tiên quyết](#yêu-cầu-tiên-quyết)
    - [Các bước cài đặt](#các-bước-cài-đặt)
  - [7. Hướng dẫn sử dụng (Usage)](#7-hướng-dẫn-sử-dụng-usage)
    - [Bước 1: Khám phá Dữ liệu (Exploratory Data Analysis)](#bước-1-khám-phá-dữ-liệu-exploratory-data-analysis)
    - [Bước 2: Tiền xử lý Dữ liệu (Preprocessing)](#bước-2-tiền-xử-lý-dữ-liệu-preprocessing)
    - [Bước 3: Xây dựng Mô hình (Modeling)](#bước-3-xây-dựng-mô-hình-modeling)
  - [8. Kết quả (Results)](#8-kết-quả-results)
    - [A. Phân tích Khám phá Dữ liệu (Key Insights from EDA)](#a-phân-tích-khám-phá-dữ-liệu-key-insights-from-eda)
    - [B. Hiệu năng Mô hình (Model Performance)](#b-hiệu-năng-mô-hình-model-performance)
  - [9. Cấu trúc Dự án (Project Structure)](#9-cấu-trúc-dự-án-project-structure)
  - [10. Thách thức \& Giải pháp (Challenges \& Solutions)](#10-thách-thức--giải-pháp-challenges--solutions)
    - [Thách thức 1: Xử lý dữ liệu cấu trúc hỗn hợp (Structured/Mixed Data)](#thách-thức-1-xử-lý-dữ-liệu-cấu-trúc-hỗn-hợp-structuredmixed-data)
    - [Thách thức 2: Feature Engineering \& Encoding thủ công](#thách-thức-2-feature-engineering--encoding-thủ-công)
    - [Thách thức 3: Mất cân bằng dữ liệu \& Đánh đổi Metrics](#thách-thức-3-mất-cân-bằng-dữ-liệu--đánh-đổi-metrics)
  - [11. Hướng phát triển (Future Improvements)](#11-hướng-phát-triển-future-improvements)
  - [12. Tác giả (Contributors)](#12-tác-giả-contributors)
  - [13. Bản quyền (License)](#13-bản-quyền-license)
    - [Mã nguồn (Source Code)](#mã-nguồn-source-code)
    - [Bộ dữ liệu (Dataset)](#bộ-dữ-liệu-dataset)
    - [Tuyên bố miễn trừ trách nhiệm (Disclaimer)](#tuyên-bố-miễn-trừ-trách-nhiệm-disclaimer)

## 3. Giới thiệu (Introduction)
* **Mô tả bài toán:** Khách hàng rời bỏ (Churn) là vấn đề nhức nhối của mọi ngân hàng. Việc mất đi một khách hàng hiện hữu gây thiệt hại lớn hơn nhiều so với chi phí để duy trì họ. Dự án này nhằm mục đích dự đoán xác suất một khách hàng sẽ đóng thẻ tín dụng dựa trên hành vi giao dịch và thông tin nhân khẩu học của họ.
* **Động lực và ứng dụng thực tế:**
    * **Động lực** Hiểu sâu về cơ chế hoạt động "bên dưới" (under-the-hood) của các thuật toán Machine Learning và kỹ thuật xử lý dữ liệu thông qua việc tự cài đặt bằng Numpy thay vì gọi thư viện có sẵn.
    * **Ứng dụng:** Hiểu sâu về cơ chế hoạt động "bên dưới" (under-the-hood) của các thuật toán Machine Learning và kỹ thuật xử lý dữ liệu thông qua việc tự cài đặt bằng Numpy thay vì gọi thư viện có sẵn.
* **Mục tiêu cụ thể:**
    * Xây dựng quy trình xử lý dữ liệu (ETL) chuẩn mực chỉ dùng Numpy..
    * Cài đặt thuật toán Logistic Regression và Gradient Descent từ con số 0.
    * Tối ưu hóa ngưỡng quyết định (Threshold) để cân bằng giữa Precision và Recall trong bối cảnh dữ liệu mất cân bằng .


## 4. Bộ dữ liệu (Dataset)
* **Nguồn dữ liệu:** Bộ dữ liệu được lấy từ [Credit Card Customers (Kaggle)](https://www.kaggle.com/sakshigoyal7/credit-card-customers), bao gồm thông tin về 10.000 khách hàng thẻ tín dụng.
* **Kích thước:** Khoảng 10,127 dòng và 20 đặc trưng (features).
* **Biến mục tiêu (Target Variable):** `Attrition_Flag` - Biến nhị phân chỉ trạng thái khách hàng:
    * `1` (Attrited Customer): Khách hàng đã rời bỏ.
    * `0` (Existing Customer): Khách hàng hiện tại.
* **Mô tả các features chính:**
    * **Thông tin nhân khẩu học:**
        * `Customer_Age`: Tuổi của khách hàng.
        * `Gender`: Giới tính (Nam/Nữ).
        * `Dependent_count`: Số người phụ thuộc.
        * `Education_Level`: Trình độ học vấn (Trung học, Đại học, Sau đại học,...).
        * `Marital_Status`: Tình trạng hôn nhân (Độc thân, Đã kết hôn, Ly hôn,...).
        * `Income_Category`: Nhóm thu nhập hàng năm.
    * **Hành vi sử dụng ngân hàng:**
        * `Card_Category`: Loại thẻ (Blue, Silver, Gold, Platinum).
        * `Months_on_book`: Thời gian gắn bó với ngân hàng (tính bằng tháng).
        * `Total_Relationship_Count`: Tổng số lượng sản phẩm/dịch vụ đang sử dụng.
        * `Credit_Limit`: Hạn mức tín dụng của thẻ.
        * `Total_Revolving_Bal`: Dư nợ quay vòng (số tiền nợ chưa thanh toán).
    * **Hoạt động giao dịch:**
        * `Months_Inactive_12_mon`: Số tháng không hoạt động trong 12 tháng qua.
        * `Contacts_Count_12_mon`: Số lần liên hệ với ngân hàng trong 12 tháng qua.
        * `Total_Trans_Amt`: Tổng số tiền giao dịch trong 12 tháng qua.
        * `Total_Trans_Ct`: Tổng số lần giao dịch trong 12 tháng qua.
* **Đặc điểm dữ liệu:**
    * Dữ liệu chứa cả biến định lượng (số) và biến định tính (chữ).
    * Có sự mất cân bằng giữa hai lớp: Tỷ lệ khách hàng rời bỏ chỉ chiếm khoảng 16%, trong khi khách hàng hiện tại chiếm 84%. Điều này đòi hỏi phải có kỹ thuật xử lý mất cân bằng dữ liệu (như SMOTE) để mô hình không bị thiên vị.

## 5. Phương pháp thực hiện (Methodology)

### A. Quy trình tiền xử lý dữ liệu

1.  **Tải và Làm sạch dữ liệu (Data Loading & Cleaning):**
    * Sử dụng np.genfromtxt để load dữ liệu vào Numpy Structured Array.
    * Loại bỏ cột rác (CLIENTNUM, Naive_Bayes...).
    * Xử lý ký tự chuỗi.

2.  **Kỹ thuật Đặc trưng (Feature Engineering):**
    * Thực hiện tạo các biến mới dựa trên khám phá dữ liệu:
        * `Trans_Per_Contact`:  Tỷ lệ giao dịch trên số lần liên hệ `Total_Trans_Ct` / `Contacts_Count_12_mon` - Đo lường hiệu quả tương tác.
        * `Is_Zero_Utilization`: Biến cờ (Flag) đánh dấu khách hàng không phát sinh dư nợ (`Avg_Utilization_Ratio` == 0).
    * Gom nhóm biến Card_Category (gộp Silver, Gold, Platinum thành nhóm "Premium") để giảm nhiễu.
    * Sử dụng các phép toán Vectorization trên mảng NumPy để tính toán tốc độ cao.

3. **Mã hóa Biến định tính (Categorical Encoding):**
    * **Ordinal Encoding:** Áp dụng cho các biến có thứ tự như `Education_Level`, `Income_Category`, `Card_Category`. Sử dụng từ điển ánh xạ (dictionary mapping) và vectorization để chuyển đổi chuỗi sang số nguyên.
    * **One-Hot Encoding:** Tự cài đặt bằng np.where cho biến danh định (Gender, Marital).
    * **Nguyên tắc "Fit on Train, Transform on Test":** Các quy tắc mã hóa (như danh sách categories) được học từ tập huấn luyện và áp dụng y hệt cho tập kiểm tra để tránh rò rỉ dữ liệu (data leakage).

4.  **Biến đổi và Chia tập dữ liệu (Transformation & Split):**
    * **Log Transformation**: Áp dụng np.log1p cho biến `Credit_Limit`, `Total_Revolving_Bal` để xử lý phân phối lệch phải (Right-skewed).
    *** Stratified Train-Test Split**: Tự cài đặt thuật toán chia dữ liệu (80% Train - 20% Test) đảm bảo giữ nguyên tỷ lệ Churn. Thuật toán hoạt động bằng cách tách chỉ số (indices) của từng lớp, xáo trộn ngẫu nhiên (np.random.shuffle) và chia theo tỷ lệ

5.  **Xử lý Mất cân bằng và Chuẩn hóa (Imbalance Handling & Scaling)**:
    * **SMOTE**: Sử dụng thư viện imbalanced-learn để sinh dữ liệu giả lập cho lớp thiểu số (Attrited) trên tập Train. Thực hiện làm tròn (rounding) các biến Binary sau khi sinh dữ liệu.
    * Standardization: Tự cài đặt quy trình chuẩn hóa Z-score:$$z = \frac{x - \mu}{\sigma}$$Trong đó $\mu$ và $\sigma$ được tính toán trên tập Train (chỉ tính trên các cột định lượng - Numeric columns) và áp dụng để transform tập Test, đảm bảo không rò rỉ dữ liệu (Data Leakage).

### B. Mô hình hóa

Mô hình **Logistic Regression** được cài đặt hoàn toàn từ đầu sử dụng Python Class và NumPy.

1.  **Cấu trúc Mô hình (Logistic Regression Class):**
    * **Hàm kích hoạt:**
        $$\sigma(z) = \frac{1}{1 + e^{-z}} \quad \text{với} \quad z = Xw + b$$
        Sử dụng `np.exp` và `np.clip` để tránh tràn số.
    * **Hàm mất mát:**
        $$J(w,b) = - \frac{1}{m} \sum_{i=1}^{m} [y^{(i)} \log(\hat{y}^{(i)}) + (1-y^{(i)}) \log(1-\hat{y}^{(i)})]$$

2.  **Thuật toán Tối ưu hóa (Gradient Descent):**
    * Cập nhật trọng số ($w$) và bias ($b$) qua từng vòng lặp (epoch) dựa trên đạo hàm của hàm mất mát:
        $$dw = \frac{1}{m} X^T (\hat{y} - y)$$
        $$db = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})$$
        $$w := w - \alpha \cdot dw, \quad b := b - \alpha \cdot db$$
    * Tất cả các phép tính đạo hàm đều sử dụng phép nhân ma trận (`np.dot`) và cơ chế Broadcasting của NumPy để tận dụng tối đa tốc độ của NumPy.

3.  **Tối ưu hóa Ngưỡng quyết định (Threshold Tuning):**
    * Thay vì sử dụng ngưỡng mặc định 0.5, mô hình thực hiện tìm kiếm ngưỡng tối ưu (trong khoảng $0.1 \to 0.9$) trên tập kiểm tra để tối đa hóa **F1-Score** và **Recall**.

4.  **Đánh giá Mô hình (Evaluation):**
    * Tự xây dựng hàm `evaluate_model` để tính toán các chỉ số:
        * **Confusion Matrix:** TP, TN, FP, FN.
        * **Accuracy:** $(TP + TN) / Total$.
        * **Precision:** $TP / (TP + FP)$.
        * **Recall:** $TP / (TP + FN)$.
        * **F1-Score:** $2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$.

## 6. Cài đặt & Thiết lập (Installation & Setup)

Để chạy dự án này trên máy cục bộ (local machine), bạn cần cài đặt môi trường Python và các thư viện cần thiết.

### Yêu cầu tiên quyết
* **Python 3.8** hoặc phiên bản cao hơn.
* Khuyến khích sử dụng **Môi trường ảo (Virtual Environment)** để tránh xung đột thư viện với hệ thống.

### Các bước cài đặt

1.  **Tạo môi trường ảo (Tùy chọn nhưng khuyến khích):**
    ```bash
    # Windows
    python -m venv venv
    venv\Scripts\activate

    # macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  **Cài đặt các thư viện phụ thuộc:**
    Chạy lệnh sau để cài đặt tất cả các thư viện cần thiết từ file `requirements.txt`:
    ```bash
    pip install -r requirements.txt
    ```

**Các thư viện chính được sử dụng:**
* `numpy`: Tính toán số học và xử lý ma trận (Core).
* `matplotlib` & `seaborn`: Trực quan hóa dữ liệu.
* `imbalanced-learn`: Xử lý mất cân bằng dữ liệu (SMOTE).
* `jupyter`: Để chạy các file notebook `.ipynb`.

## 7. Hướng dẫn sử dụng (Usage)

Dự án được chia thành 3 notebook theo trình tự logic của quy trình Khoa học Dữ liệu. Bạn cần chạy lần lượt các file theo thứ tự sau để đảm bảo luồng dữ liệu (data flow) chính xác:

### Bước 1: Khám phá Dữ liệu (Exploratory Data Analysis)
* **File:** `notebooks/01_data_exploration.ipynb`
* **Mục đích:**
    * Tải và làm sạch dữ liệu ban đầu.
    * Thực hiện phân tích thống kê mô tả.
    * Trực quan hóa các phân phối và mối tương quan giữa các biến.
    * Đặt và kiểm chứng các giả thuyết (Hypotheses) về hành vi khách hàng.

### Bước 2: Tiền xử lý Dữ liệu (Preprocessing)
* **File:** `notebooks/02_preprocessing.ipynb`
* **Mục đích:**
    * Thực hiện Feature Engineering (tạo biến mới).
    * Mã hóa các biến định tính (Encoding) bằng các hàm NumPy tự viết.
    * Chia tập dữ liệu thành Train/Test.
    * Chuẩn hóa dữ liệu số (Scaling) bằng các hàm Numpy tự viết và Cân bằng dữ liệu huấn luyện bằng SMOTE.
    * **Quan trọng:** Sau khi chạy xong, các file dữ liệu đã xử lý (dạng ma trận NumPy `.npy`) sẽ được lưu vào thư mục `data/processed/` để dùng cho bước tiếp theo.

### Bước 3: Xây dựng Mô hình (Modeling)
* **File:** `notebooks/03_modeling.ipynb`
* **Mục đích:**
    * Load dữ liệu đã xử lý từ bước 2.
    * Khởi tạo và huấn luyện mô hình **Logistic Regression** (được code từ đầu bằng NumPy).
    * Theo dõi quá trình huấn luyện qua biểu đồ Loss.
    * Tinh chỉnh ngưỡng quyết định (Threshold Tuning) để tối ưu hóa Recall.
    * Đánh giá mô hình cuối cùng trên tập Test bằng Confusion Matrix, ROC Curve và các chỉ số (Accuracy, Precision, Recall, F1-Score).

## 8. Kết quả (Results)

Dự án đã đạt được những kết quả quan trọng trong việc thấu hiểu hành vi khách hàng và xây dựng mô hình dự báo hiệu quả.

### A. Phân tích Khám phá Dữ liệu (Key Insights from EDA)

Trong quá trình phân tích, chúng tôi đã phát hiện ra các mẫu hành vi (patterns) quan trọng giúp phân biệt khách hàng rời bỏ (Churn) và khách hàng hiện tại (Existing):

1.  **Nhóm "Dấu hiệu Ngủ đông" (The Dormancy Signals):**
  Đây là nhóm chỉ số dự báo mạnh mẽ nhất, xác nhận giả thuyết về sự sụt giảm hoạt động.
    * **Tần suất giao dịch** (Hypothesis 1): Khách hàng rời bỏ có số lần giao dịch rất thấp (thường 40-50 lần/năm). Ngưỡng an toàn là trên 80 giao dịch.
    * **Giá trị giao dịch** (Hypothesis 2): Tương đồng với tần suất, tổng tiền giao dịch của nhóm rời bỏ thường dưới mức 2,500$.
    * **Sự giảm tốc** (Hypothesis 3 - Deceleration): Chỉ số Total_Ct_Chng_Q4_Q1 thấp (< 0.6) cho thấy họ đã bắt đầu giảm tần suất sử dụng ngay từ Quý 4 so với đầu năm.
      * $\rightarrow$ Kết luận: Khách hàng không rời bỏ ngay lập tức, họ "nguội lạnh" dần.

2.  **Nhóm "Không ràng buộc tài chính" (No Financial Strings):**
  Xác nhận giả thuyết về việc khách hàng không nợ tiền ngân hàng thì dễ bỏ đi.
    * **Dư nợ tín dụng** (Hypothesis 4 & 5):
      * Một tỷ lệ lớn khách hàng rời bỏ có Total_Revolving_Bal = 0.
      * Kéo theo đó, Avg_Utilization_Ratio = 0.
      * $\rightarrow$ Kết luận: Họ mở thẻ nhưng cất tủ ("Sock Drawer Syndrome"). Vì không nợ ngân hàng, rào cản rời bỏ (Switching cost) của họ bằng 0.

3.  **Nhóm "Chất lượng Quan hệ" (Relationship Quality):**
  Xác nhận giả thuyết về sự tương tác tiêu cực và độ gắn kết lỏng lẻo.
    * **Nghịch lý liên hệ** (Hypothesis 6): Càng liên hệ nhiều (>3 lần/năm), tỷ lệ rời bỏ càng cao. Đặc biệt nhóm liên hệ 6 lần có tỷ lệ churn 100%. Đây là dấu hiệu của sự phàn nàn/không hài lòng.
    * **Độ sâu sản phẩm** (Hypothesis 7): Số lượng sản phẩm nắm giữ (Total_Relationship_Count) thấp (dưới 3 sản phẩm) là dấu hiệu rủi ro cao. Khách hàng dùng càng nhiều dịch vụ (combo) thì càng khó rời bỏ.

*(Lưu ý: Các biểu đồ minh họa chi tiết có thể được xem trong notebook `01_data_exploration.ipynb`)*

### B. Hiệu năng Mô hình (Model Performance)

Mô hình **Logistic Regression** đã được huấn luyện và tinh chỉnh ngưỡng quyết định (Threshold Tuning) để tối ưu hóa cho bài toán thực tế.

**Bảng kết quả trên tập kiểm tra (Test Set):**

| Threshold | Recall (Độ nhạy) | Precision (Độ chính xác) | F1-Score | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **0.5** (Mặc định) | 83.69% | 50.94% | 0.6333 | 84.44% |
| **0.73** (Tối ưu) | **71.08%** | **67.15%** | **0.6906** | **89.78%** |

**Phân tích & So sánh:**
* Tại ngưỡng mặc định **0.5**, mô hình hoạt động theo cơ chế "thà bắt nhầm còn hơn bỏ sót" với **Recall rất cao (~83.7%)** nhưng độ chính xác (Precision) chỉ đạt mức trung bình (~50.9%). Điều này dẫn đến tỷ lệ báo động giả cao.
* Tại ngưỡng tối ưu **0.73**, F1-Score đạt đỉnh **(0.69)** nhờ sự cải thiện vượt bậc của Precision **(tăng lên ~67.2%)**, mặc dù Recall có giảm xuống mức **~71.1%**.
* **Ý nghĩa:** Việc nâng ngưỡng lên **0.73** giúp mô hình trở nên "khắt khe" và hiệu quả hơn. Ngân hàng chấp nhận bỏ qua một số trường hợp rủi ro thấp để tập trung nguồn lực vào nhóm có nguy cơ rời bỏ cao nhất. Chiến lược này giúp tối ưu hóa chi phí marketing (tránh spam khách hàng trung thành) và nâng cao tỷ lệ chuyển đổi của các chiến dịch giữ chân **(cứ 3 người được tiếp cận thì có 2 người thực sự cần thiết)**.

*(Lưu ý: Các biểu đồ minh họa và số liệu chi tiết có thể được xem trong notebook `03_modeling.ipynb`)*


## 9. Cấu trúc Dự án (Project Structure)

Dự án được tổ chức theo cấu trúc tiêu chuẩn để đảm bảo tính rõ ràng, dễ bảo trì và tái sử dụng.

```text
Credit Card Churn Prediction/       <-- Thư mục gốc dự án (MSSV)
├── data/                      <-- Chứa dữ liệu đầu vào và đầu ra
│   ├── processed/                   <-- Dữ liệu đã qua xử lý (file .npy sau bước Preprocessing)
│   └── raw/                         <-- Dữ liệu thô ban đầu (BankChurners.csv)
├── notebooks/                 <-- Các Jupyter Notebook chứa code chính
│   ├── 01_data_exploration.ipynb    <-- Notebook thực hiện EDA & Trực quan hóa
│   ├── 02_preprocessing.ipynb       <-- Notebook xử lý, làm sạch và mã hóa dữ liệu
│   └── 03_modeling.ipynb            <-- Notebook xây dựng, huấn luyện và đánh giá mô hình
├── src/                       <-- Mã nguồn Python
│   ├── __init__.py                  
│   ├── data_processing.py           <-- Cung cấp các hàm load và xử lý dữ liệu
│   ├── models.py                    <-- Cung cấp các hàm xây dựng và đánh giá mô hình
│   └── visualization.py             <-- Cung cấp các hàm trực quan hóa dữ liệu
├── README.md                  <-- Tài liệu hướng dẫn chi tiết về dự án
└── requirements.txt           <-- Danh sách các thư viện cần thiết
```

## 10. Thách thức & Giải pháp (Challenges & Solutions)

Trong quá trình thực hiện dự án với ràng buộc "Pure Numpy" (chỉ sử dụng thư viện NumPy cho các tác vụ xử lý chính), nhóm đã đối mặt với nhiều rào cản kỹ thuật và đã áp dụng các giải pháp cụ thể sau:

### Thách thức 1: Xử lý dữ liệu cấu trúc hỗn hợp (Structured/Mixed Data)
* **Vấn đề:** Không giống như Pandas DataFrame linh hoạt, mảng NumPy truyền thống yêu cầu các phần tử phải đồng nhất kiểu dữ liệu (chỉ toàn số hoặc toàn chuỗi). Tuy nhiên, dữ liệu thực tế bao gồm cả định lượng (float/int) và định tính (string). (homogeneous). Tuy nhiên, bộ dữ liệu thực tế chứa cả biến định lượng (số) và biến định tính (chuỗi ký tự).
* **Giải pháp:**
    * Sử dụng Numpy Structured Arrays: Load dữ liệu bằng np.genfromtxt với tham số dtype=None, names=True. Điều này cho phép mỗi cột có một kiểu dữ liệu riêng biệt nhưng vẫn nằm trong một mảng thống nhất.
    * Sử dụng thư viện con numpy.lib.recfunctions: Để thực hiện các thao tác phức tạp như thêm cột mới (append_fields) hoặc xóa cột (drop_fields) mà không làm hỏng cấu trúc mảng.

### Thách thức 2: Feature Engineering & Encoding thủ công
* **Vấn đề:** Thiếu vắng các hàm tiện ích mạnh mẽ như pd.get_dummies() hay df.apply(). Việc tạo biến mới hoặc mã hóa One-Hot đòi hỏi tính toán vector hóa thủ công.
* **Giải pháp:** Tận dụng sức mạnh của Vectorization và Broadcasting::
    1.  **Tạo biến mới**: Thực hiện phép tính trực tiếp trên toàn bộ cột (ví dụ: `col_A / col_B`) thay vì dùng vòng lặp, giúp tăng tốc độ xử lý gấp nhiều lần.
    2.  **One-Hot Encoding**: Sử dụng cơ chế so sánh broadcasting `(column[:, None] == unique_values)` để tạo ra ma trận nhị phân ngay lập tức mà không cần thư viện hỗ trợ.

### Thách thức 3: Mất cân bằng dữ liệu & Đánh đổi Metrics
* **Vấn đề:** Với tỷ lệ khách hàng rời bỏ chỉ chiếm ~16%, mô hình ban đầu đạt Accuracy cao (84%) nhưng lại bỏ sót rất nhiều khách hàng quan trọng (Precision thấp ~50%).
* **Giải pháp:**
    1.  **Resampling:** Tích hợp kỹ thuật **SMOTE** (Synthetic Minority Over-sampling Technique) để sinh dữ liệu giả lập, cân bằng tỷ lệ 50:50 trong quá trình huấn luyện.
    2.  **Tối ưu hóa Ngưỡng (Threshold Tuning):** Thay vì giữ ngưỡng mặc định 0.5, chúng tôi đã thực hiện tìm kiếm và nâng ngưỡng quyết định lên **0.73**. Chiến lược này giúp mô hình "khắt khe" hơn, cải thiện đáng kể Precision (từ 50% lên ~67%) và F1-Score, đảm bảo nguồn lực ngân hàng được tập trung đúng vào nhóm khách hàng rủi ro cao nhất.

## 11. Hướng phát triển (Future Improvements)

Mặc dù dự án đã đạt được các mục tiêu ban đầu, vẫn còn nhiều tiềm năng để cải thiện và mở rộng trong tương lai:

1.  **Cải tiến Mô hình:**
    * **Regularization:** Cài đặt thêm kỹ thuật điều chuẩn (L1/L2 Regularization) vào class Logistic Regression để giảm thiểu nguy cơ quá khớp (overfitting) và chọn lọc đặc trưng tốt hơn.
    * **Mô hình nâng cao:** Thử thách cài đặt các thuật toán phi tuyến tính như Neural Networks (Mạng nơ-ron đa lớp) từ đầu bằng Numpy (sử dụng Forward/Backward propagation thủ công) để nắm bắt các mẫu hành vi phức tạp hơn.

2.  **Tối ưu hóa Kỹ thuật:**
    * **Mini-batch Gradient Descent**: Chuyển từ Batch GD (xử lý toàn bộ dữ liệu một lúc) sang Mini-batch GD để mô hình hội tụ nhanh hơn và có khả năng huấn luyện trên các tập dữ liệu lớn (Big Data) vượt quá dung lượng RAM.
    * **Matrix Optimization**: Nghiên cứu sử dụng np.einsum (Einstein summation) để tối ưu hóa hơn nữa các phép nhân ma trận phức tạp.

3.  **Triển khai & Ứng dụng (Deployment):**
    * API hóa: Đóng gói Class LogisticRegressionNumpy và bộ tham số đã huấn luyện (weights, bias) thành một API nhẹ (sử dụng FastAPI hoặc Flask).
    * Dashboard: Xây dựng giao diện trực quan (Streamlit) cho phép nhân viên tín dụng nhập thông tin khách hàng và nhận kết quả dự báo thời gian thực kèm theo giải thích lý do (dựa trên trọng số của Feature Importance).

## 12. Tác giả (Contributors)

Dự án này được thực hiện bởi:

* **Họ và tên:** Nguyễn Hữu Phúc
* **Mã số sinh viên:** 23127248
* **Trường:** Đại học Khoa học Tự nhiên, ĐHQG-HCM (VNU-HCM University of Science)
* **Email liên hệ:** nhphuc23@clc.fitus.edu.vn
* **Github link:** [Credit Card Customer](https://github.com/hvpng/Credit-Card-Customer)

Mọi ý kiến đóng góp hoặc thắc mắc về dự án, xin vui lòng liên hệ qua email. Rất mong nhận được sự phản hồi từ thầy và các bạn!

## 13. Bản quyền (License)

### Mã nguồn (Source Code)
Dự án này được phân phối dưới giấy phép **MIT License**. Điều này có nghĩa là bạn được tự do sử dụng, sao chép, sửa đổi, hợp nhất, xuất bản, phân phối, cấp phép lại và/hoặc bán các bản sao của Phần mềm, với điều kiện phải giữ lại thông báo bản quyền và trích dẫn tác giả gốc.

Xem chi tiết tại file [LICENSE](LICENSE).

### Bộ dữ liệu (Dataset)
Bộ dữ liệu *Credit Card Customers* được sử dụng trong dự án này thuộc quyền sở hữu của **Sakshi Goyal** và được chia sẻ trên Kaggle. Mọi quyền liên quan đến dữ liệu tuân theo giấy phép gốc của tác giả.

### Tuyên bố miễn trừ trách nhiệm (Disclaimer)
Dự án này được thực hiện cho mục đích giáo dục và nghiên cứu học thuật. Tác giả không chịu trách nhiệm về bất kỳ thiệt hại hoặc tổn thất nào phát sinh từ việc sử dụng mã nguồn hoặc thông tin trong dự án này vào mục đích thương mại hoặc ra quyết định thực tế.
Beta
0 / 10
used queries
1