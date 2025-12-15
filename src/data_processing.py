import numpy as np
import numpy.lib.recfunctions as rfn
from imblearn.over_sampling import SMOTE

def clean_churn_data(raw_data):

    all_names = list(raw_data.dtype.names)
    keep_names = all_names[1:-2]
    cleaned_data = raw_data[keep_names].copy()
    
    for name in cleaned_data.dtype.names:
        col_data = cleaned_data[name]
        if np.issubdtype(col_data.dtype, np.str_) or np.issubdtype(col_data.dtype, np.bytes_):
            cleaned_data[name] = np.char.strip(col_data, '"')
            
    return cleaned_data

def check_data_quality(data):
    n_rows = data.shape[0]
    
    for name in data.dtype.names:
        col = data[name]
        if np.issubdtype(col.dtype, np.number):
            if np.issubdtype(col.dtype, np.floating):
                num_nan = np.sum(np.isnan(col))
            else:
                num_nan = 0 
                
            status = f"NaN: {num_nan:4d}" if num_nan > 0 else "0"
            print(f"{name:35s} | numeric | {status}")
            
        else:
            num_empty = np.sum(col == "")
            num_unknown = np.sum(col == "Unknown")
            
            details = []
            if num_empty > 0: details.append(f"Empty: {num_empty}")
            if num_unknown > 0: details.append(f"'Unknown': {num_unknown}")
            if details:
                print(f"{name:35s} | string  | { ' | '.join(details) }")
            else:
                print(f"{name:35s} | string  | 0")

    unique_rows, unique_idx = np.unique(data, return_index=True)
    num_dup = n_rows - unique_idx.size
    
    if num_dup > 0:
        print(f"\nSố dòng trung lặp: {num_dup}")
    else:
        print("\nKhông có dòng trùng lặp.")

def print_data_sanity_checks(data):
    names = set(data.dtype.names)
    n_rows = data.shape[0]

    def col(name):
        if np.issubdtype(data[name].dtype, np.number):
            return data[name]
        return data[name].astype(float)

    print(f"Tổng số bản ghi: {n_rows}")
    print(f"{'Tiêu chí kiểm tra (Cột)':<35} | {'Trạng thái':<6} | {'Vi phạm':<8} | {'Quy tắc'}")
    print("-" * 100)

    # --- A. RANGE CHECKS (Kiểm tra miền giá trị) ---
    checks = [
        ("Customer_Age", lambda x: x <= 0, "Tuổi <= 0"),
        ("Dependent_count", lambda x: x < 0, "Người phụ thuộc < 0"),
        ("Months_on_book", lambda x: x <= 0, "Thời gian KH <= 0"),
        ("Total_Relationship_Count", lambda x: x < 1, "Số lượng quan hệ < 1"),
        ("Months_Inactive_12_mon", lambda x: (x < 0) | (x > 12), "Tháng Inactive ngoài [0, 12]"),
        ("Contacts_Count_12_mon", lambda x: x < 0, "Số lần liên hệ < 0"),
        ("Credit_Limit", lambda x: x <= 0, "Hạn mức tín dụng <= 0"),
        ("Total_Revolving_Bal", lambda x: x < 0, "Dư nợ < 0"),
        ("Total_Trans_Amt", lambda x: x < 0, "Tổng tiền giao dịch < 0"),
        ("Total_Trans_Ct", lambda x: x < 0, "Tổng số lần giao dịch < 0"),
        ("Avg_Utilization_Ratio", lambda x: (x < 0) | (x > 1), "Tỷ lệ sử dụng ngoài [0, 1]"),
    ]

    for name, condition, msg in checks:
        if name in names:
            c = col(name)
            n_invalid = np.sum(condition(c))
            status = "FAIL" if n_invalid > 0 else "PASS"
            # In ra tất cả các dòng, kể cả PASS
            print(f"{name:<35} | {status:<10} | {n_invalid:<8d} | {msg}")
        else:
            print(f"{name:<35} | N/A    | -        | Không tìm thấy cột")

    print("-" * 100)
    print("--- Kiểm tra logic giữa các cột ---")

    if "Total_Revolving_Bal" in names and "Credit_Limit" in names:
        bal = col("Total_Revolving_Bal")
        limit = col("Credit_Limit")
        n_logic_err = np.sum(bal > (limit + 0.01))
        status = "FAIL" if n_logic_err > 0 else "PASS"
        print(f"{'Balance vs Limit':<35} | {status:<10} | {n_logic_err:<8d} | Balance > Limit")

    if "Avg_Utilization_Ratio" in names and "Total_Revolving_Bal" in names and "Credit_Limit" in names:
        ratio = col("Avg_Utilization_Ratio")
        bal = col("Total_Revolving_Bal")
        limit = col("Credit_Limit")
        
        calc_ratio = bal / limit
        calc_ratio = np.nan_to_num(calc_ratio) 
        
        diff = np.abs(ratio - calc_ratio)
        n_inconsistent = np.sum(diff > 0.001) 
        
        status = "WARN" if n_inconsistent > 0 else "PASS"
        print(f"{'Ratio Consistency':<35} | {status:<10} | {n_inconsistent:<8d} | Ratio != Bal/Limit (>0.001)")

def check_outliers_iqr(data):
    print("\n=== OUTLIER CHECK REPORT (IQR Method) ===")
    print(f"{'Tên cột':<30} | {'Số lượng':<8} | {'Tỷ lệ (%)':<10} | {'Range chấp nhận'}")
    print("-" * 90)

    numeric_cols = [
        name for name in data.dtype.names 
        if np.issubdtype(data.dtype[name], np.number)
    ]

    for col_name in numeric_cols:
        col_data = data[col_name].astype(float)

        Q1 = np.percentile(col_data, 25)
        Q3 = np.percentile(col_data, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_mask = (col_data < lower_bound) | (col_data > upper_bound)
        num_outliers = np.sum(outliers_mask)
        
        if num_outliers > 0:
            percent = (num_outliers / len(col_data)) * 100
            range_str = f"[{lower_bound:.1f}, {upper_bound:.1f}]"
            print(f"{col_name:<30} | {num_outliers:<8d} | {percent:<10.2f} | {range_str}")
        else:
            print(f"{col_name:<30} | 0        | 0.00       | OK")

def get_target(data, target_col = "Attrition_Flag", positive_label = "Attrited Customer"):
    y = (data[target_col] == positive_label).astype(int)
    return y

def perform_feature_engineering(data):
    total_trans = data['Total_Trans_Ct'].astype(float)
    contacts = data['Contacts_Count_12_mon'].astype(float).copy()
    
    contacts[contacts == 0] = 1.0
    trans_per_contact = total_trans / contacts 
    is_zero_util = (data['Avg_Utilization_Ratio'] == 0).astype(int)
    card_cat = data['Card_Category']
    card_grouped = np.where(card_cat == 'Blue', 'Blue', 'Premium')
    
    data_new = rfn.append_fields(
        data, 
        names=['Trans_Per_Contact', 'Is_Zero_Utilization', 'Card_Category_Grouped'],
        data=[trans_per_contact, is_zero_util, card_grouped],
        dtypes=[float, int, '<U10'],
        usemask=False
    )
    
    final_data = rfn.drop_fields(data_new, ['Card_Category'])
    
    print(f"Đã thêm 2 cột mới và xử lý 'Card_Category'. Số cột hiện tại: {len(final_data.dtype.names)}")
    return final_data

def perform_encoding(data):
    y = np.where(data['Attrition_Flag'] == 'Attrited Customer', 1, 0)
    edu_map = {
        'Unknown': 0, 'Uneducated': 1, 'High School': 2, 'College': 3, 
        'Graduate': 4, 'Post-Graduate': 5, 'Doctorate': 6
    }
    edu_col = np.array([edu_map.get(x, 0) for x in data['Education_Level']])
    
    inc_map = {
        'Unknown': 0, 'Less than $40K': 1, '$40K - $60K': 2, 
        '$60K - $80K': 3, '$80K - $120K': 4, '$120K +': 5
    }
    inc_col = np.array([inc_map.get(x, 0) for x in data['Income_Category']])
    
    # Gender (Binary): M -> 1, F -> 0
    gender_M = np.where(data['Gender'] == 'M', 1, 0)
    
    # Marital Status: Tạo cột cho Single, Divorced, Unknown (Bỏ Married làm base)
    marital_single = np.where(data['Marital_Status'] == 'Single', 1, 0)
    marital_divorced = np.where(data['Marital_Status'] == 'Divorced', 1, 0)
    marital_unknown = np.where(data['Marital_Status'] == 'Unknown', 1, 0)
    
    # Card Category Grouped: Premium -> 1, Blue -> 0
    card_premium = np.where(data['Card_Category_Grouped'] == 'Premium', 1, 0)
    
    # 4. Gom nhóm Biến số (Numerical Features)
    # Ta chủ động KHÔNG chọn 'Avg_Open_To_Buy'
    selected_numeric_cols = [
        'Dependent_count', 
        'Months_on_book',
        'Customer_Age',
        'Total_Relationship_Count',
        'Months_Inactive_12_mon', 
        'Contacts_Count_12_mon', 
        'Credit_Limit',             # Thay thế Avg_Open_To_Buy
        'Total_Revolving_Bal', 
        'Total_Trans_Ct',
        'Total_Trans_Amt',
        'Total_Amt_Chng_Q4_Q1',
        'Total_Ct_Chng_Q4_Q1', 
        'Avg_Utilization_Ratio',
        'Trans_Per_Contact',        # Biến mới tạo
        'Is_Zero_Utilization'       # Biến mới tạo
    ]
    
    numeric_data_list = [data[col].astype(float) for col in selected_numeric_cols]
    
    all_columns_data = numeric_data_list + [
        edu_col, inc_col,                                  # Ordinal
        gender_M,                                          # Gender
        marital_single, marital_divorced, marital_unknown, # Marital
        card_premium                                       # Card
    ]
    
    X = np.column_stack(all_columns_data)
    
    feature_names = selected_numeric_cols + [
        'Education_Level', 'Income_Category',
        'Gender_M',
        'Marital_Single', 'Marital_Divorced', 'Marital_Unknown',
        'Card_Is_Premium'
    ]
    
    print(f"Encoding hoan tat.")
    print(f"- Kich thuoc ma tran X: {X.shape}")
    print(f"- Kich thuoc vector y: {y.shape}")
    return X, y, np.array(feature_names)

def perform_log_transformation(X, feature_names, cols_to_log):
    X_new = X.copy()
    
    for col_name in cols_to_log:
        indices = np.where(feature_names == col_name)[0]
        if len(indices) > 0:
            idx = indices[0]
            # log1p là log(1+x), an toàn với số 0
            X_new[:, idx] = np.log1p(X_new[:, idx])
            print(f"Đã log transform cột: {col_name}")
        else:
            print(f"Warning: Khong tim thay cot {col_name}")
            
    return X_new

def split_data_numpy(X, y, test_size=0.2, seed=42):
    np.random.seed(seed)
    classes = np.unique(y)
    
    train_indices = []
    test_indices = []
    
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        
        np.random.shuffle(cls_indices)
        
        n_test = int(len(cls_indices) * test_size)
        
        test_indices.extend(cls_indices[:n_test])
        train_indices.extend(cls_indices[n_test:])
    
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    print(f"- Train shape: {X_train.shape}")
    print(f"- Test shape:  {X_test.shape}")
    
    return X_train, X_test, y_train, y_test

def handle_imbalanced_with_smote(X_train, y_train, feature_names, k_neighbors=5, seed=42):
    smote = SMOTE(k_neighbors=k_neighbors, random_state=seed)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    numeric_cols = [
        'Dependent_count', 
        'Months_on_book',
        'Customer_Age',
        'Total_Relationship_Count',
        'Months_Inactive_12_mon', 
        'Contacts_Count_12_mon', 
        'Credit_Limit',
        'Total_Revolving_Bal', 
        'Total_Trans_Ct',
        'Total_Trans_Amt',
        'Total_Amt_Chng_Q4_Q1',
        'Total_Ct_Chng_Q4_Q1', 
        'Avg_Utilization_Ratio',
        'Trans_Per_Contact'
    ]
    
    for i, col_name in enumerate(feature_names):
        if col_name not in numeric_cols:
            # Làm tròn về 0 hoặc 1 (round)
            X_resampled[:, i] = np.round(X_resampled[:, i])
            
    print(f"- Truoc khi SMOTE: {X_train.shape[0]} mau")
    print(f"- Sau khi SMOTE:   {X_resampled.shape[0]} mau")
    print(f"    - X_train_res shape: {X_resampled.shape} (Đã tăng lên)")
    print(f"    - y_train_res shape: {y_resampled.shape}")
    print(f"    - Số lượng Churn (1): {np.sum(y_resampled)}")
    print(f"    - Số lượng Existing (0): {len(y_resampled) - np.sum(y_resampled)}")

    churn_pct = np.mean(y_resampled) * 100
    print(f"    - Tỷ lệ Churn: {churn_pct:.2f}%\n")

    if churn_pct == 50.0:
        print("Dữ liệu Train đã được cân bằng hoàn hảo!")
    else:
        print("Có chút sai lệch, hãy kiểm tra lại.")
    
    return X_resampled, y_resampled

def standardize_data_numpy(X_train, X_test, feature_names):
    numeric_cols_to_scale = [
        'Dependent_count', 
        'Months_on_book',
        'Customer_Age',
        'Total_Relationship_Count',
        'Months_Inactive_12_mon', 
        'Contacts_Count_12_mon', 
        'Credit_Limit',
        'Total_Revolving_Bal', 
        'Total_Trans_Ct',
        'Total_Trans_Amt',
        'Total_Amt_Chng_Q4_Q1',
        'Total_Ct_Chng_Q4_Q1', 
        'Avg_Utilization_Ratio',
        'Trans_Per_Contact'
    ]
    
    X_train_new = X_train.copy()
    X_test_new = X_test.copy()
    
    scale_indices = []
    for col in numeric_cols_to_scale:
        idx = np.where(feature_names == col)[0]
        if len(idx) > 0:
            scale_indices.append(idx[0])
            
    scale_indices = np.array(scale_indices)
    X_train_sub = X_train[:, scale_indices]
    
    mean_vals = np.mean(X_train_sub, axis=0)
    std_vals = np.std(X_train_sub, axis=0)
    std_vals[std_vals == 0] = 1.0
    
    X_train_new[:, scale_indices] = (X_train[:, scale_indices] - mean_vals) / std_vals
    X_test_new[:, scale_indices] = (X_test[:, scale_indices] - mean_vals) / std_vals
    
    print(f"Da chuan hoa {len(scale_indices)} cot numeric.")
    return X_train_new, X_test_new, mean_vals, std_vals