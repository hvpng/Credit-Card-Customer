import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math


def plot_target_pie(y):
    num_churn = np.sum(y == 1)
    num_non_churn = np.sum(y == 0)

    labels = ["Existing Customer", "Attrited Customer"]
    sizes = [num_non_churn, num_churn]

    plt.figure(figsize=(5, 5))
    plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title("Attrition_Flag Distribution")
    plt.show()

def visualize_all_categorical(data):
    # 1. Định nghĩa thứ tự logic cho biến Ordinal
    edu_order = [
        'Uneducated', 'High School', 'College', 'Graduate', 'Post-Graduate', 'Doctorate', 'Unknown'
    ]
    income_order = [
        'Less than $40K', '$40K - $60K', '$60K - $80K', '$80K - $120K', '$120K +', 'Unknown'
    ]
    
    # 2. Cấu hình: (Tên cột, Tiêu đề, Bảng màu, List thứ tự (None nếu muốn sort theo count))
    configs = [
        ('Gender', 'Phân bố Giới tính', 'pastel', None),
        ('Education_Level', 'Trình độ học vấn', 'magma', edu_order),       # Có thứ tự
        ('Marital_Status', 'Tình trạng hôn nhân', 'Set2', None),
        ('Income_Category', 'Nhóm thu nhập', 'coolwarm', income_order),   # Có thứ tự
        ('Card_Category', 'Loại thẻ', 'Accent', None)
    ]
    
    n_plots = len(configs)
    n_cols = 3 
    n_rows = math.ceil(n_plots / n_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
    axes = axes.flatten()
    
    fig.suptitle('Phân phối biến định tính', fontsize=20, y=0.98)
    
    for i, (col_name, title, palette, custom_order) in enumerate(configs):
        ax = axes[i]
        
        if col_name not in data.dtype.names:
            ax.text(0.5, 0.5, f"Missing: {col_name}", ha='center')
            continue

        col_data = data[col_name]
        unique_vals, counts = np.unique(col_data, return_counts=True)
        
        if custom_order:
            ordered_vals = [v for v in custom_order if v in unique_vals]
            
            counts_map = dict(zip(unique_vals, counts))
            
            final_vals = np.array(ordered_vals)
            final_counts = np.array([counts_map[v] for v in ordered_vals])
            
        else:
            sorted_indices = np.argsort(-counts)
            final_vals = unique_vals[sorted_indices]
            final_counts = counts[sorted_indices]
        
        sns.barplot(x=final_vals, y=final_counts, ax=ax, palette=palette, hue=final_vals, legend=False)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('Số lượng')
        ax.set_xticks(range(len(final_vals)))
        ax.set_xticklabels(final_vals, rotation=45, ha='right', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        
        for idx, val in enumerate(final_counts):
            pct = (val / len(col_data)) * 100
            ax.text(idx, val + 50, f"{val}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=9, fontweight='bold')

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def analyze_numeric_distributions(data):
    try:
        age = data['Customer_Age'].astype(float)
        credit = data['Credit_Limit'].astype(float)
        trans_amt = data['Total_Trans_Amt'].astype(float)
        trans_ct = data['Total_Trans_Ct'].astype(float)
        amt_chng = data['Total_Amt_Chng_Q4_Q1'].astype(float)
        ct_chng = data['Total_Ct_Chng_Q4_Q1'].astype(float)
    except ValueError:
        print("Lỗi: Dữ liệu chứa ký tự không hợp lệ.")
        return
    
    print(f"1. Age:          Mean={np.mean(age):.2f}, Median={np.median(age):.2f}")
    print(f"2. Credit Limit: Mean={np.mean(credit):.2f}, Median={np.median(credit):.2f} (Skewed?)")
    print(f"3. Trans Amt:    Mean={np.mean(trans_amt):.2f}, Range=[{np.min(trans_amt)}, {np.max(trans_amt)}]")
    print(f"4. Trans Ct:     Mean={np.mean(trans_ct):.2f}, Range=[{np.min(trans_ct)}, {np.max(trans_ct)}]")
    print(f"5. Amt Change:   Mean={np.mean(amt_chng):.2f}, Median={np.median(amt_chng):.2f}")
    print(f"6. Ct Change:    Mean={np.mean(ct_chng):.2f}, Median={np.median(ct_chng):.2f}")

    fig, axes = plt.subplots(3, 2, figsize=(16, 15))
    fig.suptitle('Phân phối 6 biến định lượng cốt lõi (Core Numerical Distributions)', fontsize=20, y=0.99)
    
    plots = [
        (age, 'Tuổi (Customer Age)', '#5D6D7E', axes[0,0]),
        (credit, 'Hạn mức tín dụng (Credit Limit)', '#2874A6', axes[0,1]),
        
        (trans_amt, 'Tổng tiền giao dịch (Trans Amount)', '#229954', axes[1,0]),
        (trans_ct, 'Tổng số lần giao dịch (Trans Count)', '#D35400', axes[1,1]),
        
        (amt_chng, 'Thay đổi số tiền (Amt Change Q4/Q1)', '#8E44AD', axes[2,0]),
        (ct_chng, 'Thay đổi số lần (Count Change Q4/Q1)', '#C0392B', axes[2,1])
    ]

    for data_col, title, color, ax in plots:
        sns.histplot(data_col, kde=True, bins=40, color=color, ax=ax)
        ax.set_title(title, fontweight='bold', fontsize=12)
        ax.set_xlabel('')
        ax.set_ylabel('Count')
        
        if 'Change' in title:
            ax.axvline(x=1.0, color='red', linestyle='--', linewidth=1.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.show()

def plot_correlation_heatmap(data):    
    numeric_cols = [
        name for name in data.dtype.names 
        if np.issubdtype(data.dtype[name], np.number)
    ]
    
    matrix_data = np.column_stack([data[name].astype(float) for name in numeric_cols])
    
    corr_matrix = np.corrcoef(matrix_data, rowvar=False)
    
    plt.figure(figsize=(14, 12))
    plt.title('Ma trận tương quan (Correlation Matrix)', fontsize=16, fontweight='bold', y=1.02)
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt=".2f", 
        cmap='RdBu_r', 
        center=0,          
        xticklabels=numeric_cols,
        yticklabels=numeric_cols,
        mask=mask,
        linewidths=0.5,
        cbar_kws={"shrink": .8}
    )
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def analyze_h1_activity(data):
    total_ct = data['Total_Trans_Ct'].astype(float)
    total_amt = data['Total_Trans_Amt'].astype(float)
    y = data['Attrition_Flag']

    mask_existing = (y == 'Existing Customer')
    mask_attrited = (y == 'Attrited Customer')
    
    plt.figure(figsize=(10, 7)) 
    
    plt.scatter(total_ct[mask_existing], total_amt[mask_existing], 
                c='lightgray', alpha=0.5, label="Existing Customer", s=50)
    
    plt.scatter(total_ct[mask_attrited], total_amt[mask_attrited], 
                c="#A5C41B", alpha=0.6, label="Attrited Customer", s=50)

    plt.xlabel("Tổng số lần giao dịch (Total_Trans_Ct)", fontsize=11)
    plt.ylabel("Tổng số tiền giao dịch (Total_Trans_Amt)", fontsize=11)
    plt.title("H1: Phân tích hành vi - Sự im lặng chết người", fontsize=14, fontweight='bold')
    
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()

def analyze_h2_friction_clean(data):
    contacts = data['Contacts_Count_12_mon']
    target = data['Attrition_Flag']
    
    contact_vals = np.unique(contacts)
    churn_rates = []
    
    for v in contact_vals:
        mask_val = (contacts == v)
        total = np.sum(mask_val)
        n_churn = np.sum((target == 'Attrited Customer') & mask_val)
        rate = (n_churn / total) * 100 if total > 0 else 0
        churn_rates.append(rate)

    plt.figure(figsize=(10, 6))
    
    sns.barplot(x=contact_vals, y=churn_rates, palette='Blues', hue=contact_vals, legend=False)
    
    plt.title('H2: Tỷ lệ Rời bỏ theo Số lần liên hệ (Contacts Count)', fontsize=14, fontweight='bold')
    plt.xlabel('Số lần liên hệ (Contacts Count)', fontsize=12)
    plt.ylabel('Tỷ lệ Rời bỏ (%)', fontsize=12)
    plt.ylim(0, 110)
    
    for i, v in enumerate(churn_rates):
        plt.text(i, v + 2, f"{v:.1f}%", ha='center', color='black', fontweight='bold')

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def analyze_h3_utilization(data):
    utilization = data['Avg_Utilization_Ratio'].astype(float)
    target = data['Attrition_Flag']

    plt.figure(figsize=(10, 6))
    
    sns.kdeplot(
        x=utilization, 
        hue=target, 
        fill=True, 
        common_norm=False, 
        palette={'Existing Customer': '#BDC3C7', 'Attrited Customer': '#E74C3C'},
        alpha=0.5,
        linewidth=2
    )
    
    plt.title('H3: Phân phối Tỷ lệ sử dụng hạn mức (Avg_Utilization_Ratio)', fontsize=14, fontweight='bold')
    plt.xlabel('Tỷ lệ sử dụng (0.0 - 1.0)', fontsize=12)
    plt.ylabel('Mật độ (Density)', fontsize=12)

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def analyze_h4_deceleration(data):
    change_ratio = data['Total_Ct_Chng_Q4_Q1'].astype(float)
    target = data['Attrition_Flag']

    plt.figure(figsize=(10, 6))
    
    sns.kdeplot(
        x=change_ratio, 
        hue=target, 
        fill=True, 
        common_norm=False, 
        palette={'Existing Customer': '#BDC3C7', 'Attrited Customer': '#8E44AD'},
        alpha=0.5,
        linewidth=2
    )
    
    plt.title('H4: Sự thay đổi hành vi (Q4 so với Q1) - Cú sốc giảm tốc', fontsize=14, fontweight='bold')
    plt.xlabel('Tỷ lệ thay đổi Q4/Q1 (Total_Ct_Chng_Q4_Q1)', fontsize=12)
    plt.ylabel('Mật độ phân phối', fontsize=12)
    plt.xlim(0, 1.5)

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def analyze_h5_revolving_bal(data):
    rev_bal = data['Total_Revolving_Bal'].astype(float)
    target = data['Attrition_Flag']

    plt.figure(figsize=(10, 6))
    
    sns.kdeplot(
        x=rev_bal, 
        hue=target, 
        fill=True, 
        common_norm=False, 
        palette={'Existing Customer': '#BDC3C7', 'Attrited Customer': '#C0392B'},
        alpha=0.5,
        linewidth=2,
        cut=0 
    )
    
    plt.title('H5: Phân phối Dư nợ quay vòng (Total_Revolving_Bal)', fontsize=14, fontweight='bold')
    plt.xlabel('Dư nợ hiện tại (USD)', fontsize=12)
    plt.ylabel('Mật độ phân phối', fontsize=12)

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def analyze_h6_dormancy(data):
    months_inactive = data['Months_Inactive_12_mon'].astype(int)
    target = data['Attrition_Flag']
    
    unique_months = np.unique(months_inactive)
    churn_rates = []
    
    for m in unique_months:
        mask = (months_inactive == m)
        total = np.sum(mask)
        n_churn = np.sum((target == 'Attrited Customer') & mask)
        rate = (n_churn / total) * 100 if total > 0 else 0
        churn_rates.append(rate)

    plt.figure(figsize=(10, 6))
    
    sns.barplot(x=unique_months, y=churn_rates, palette='Reds', hue=unique_months, legend=False)
    
    plt.title('H6: Tỷ lệ Rời bỏ theo Thời gian ngủ đông (Months Inactive)', fontsize=14, fontweight='bold')
    plt.xlabel('Số tháng không hoạt động trong năm (Months)', fontsize=12)
    plt.ylabel('Tỷ lệ Rời bỏ (%)', fontsize=12)
    plt.ylim(0, max(churn_rates) + 10)
    
    for i, v in enumerate(churn_rates):
        fw = 'bold' if v > 16.1 else 'normal'
        plt.text(i, v + 1, f"{v:.1f}%", ha='center', color='black', fontweight=fw)

    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def analyze_h7_income(data):
    income = data['Income_Category']
    target = data['Attrition_Flag']
    
    income_order = [
        'Less than $40K', '$40K - $60K', '$60K - $80K', '$80K - $120K', '$120K +', 'Unknown'
    ]
    
    churn_rates = []
    labels = []
    
    for inc in income_order:
        if inc in np.unique(income):
            mask = (income == inc)
            total = np.sum(mask)
            n_churn = np.sum((target == 'Attrited Customer') & mask)
            rate = (n_churn / total) * 100 if total > 0 else 0
            
            churn_rates.append(rate)
            labels.append(inc)

    plt.figure(figsize=(12, 6))
    
    colors = sns.color_palette("Blues", len(labels)-1) + [(0.8, 0.8, 0.8)]
    
    sns.barplot(x=labels, y=churn_rates, hue=labels, palette=colors, legend=False)
    
    plt.title('H7: Tỷ lệ Rời bỏ theo Nhóm Thu nhập (Income Category)', fontsize=14, fontweight='bold')
    plt.xlabel('Nhóm thu nhập hàng năm', fontsize=12)
    plt.ylabel('Tỷ lệ Rời bỏ (%)', fontsize=12)
    plt.ylim(0, 25)
    
    for i, v in enumerate(churn_rates):
        fw = 'bold' if v > 16.1 else 'normal'
        color = 'red' if v > 16.1 else 'black'
        plt.text(i, v + 0.5, f"{v:.1f}%", ha='center', color=color, fontweight=fw)

    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix'):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    cm = np.array([[TN, FP], [FN, TP]])
    
    labels = [f"TN\n{TN}", f"FP\n{FP}", f"FN\n{FN}", f"TP\n{TP}"]
    labels = np.asarray(labels).reshape(2,2)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=False,
                xticklabels=['Existing (0)', 'Attrited (1)'],
                yticklabels=['Existing (0)', 'Attrited (1)'])
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.show()

def plot_roc_curve(y_true, y_prob):
    desc_score_indices = np.argsort(y_prob)[::-1]
    y_prob_sorted = y_prob[desc_score_indices]
    y_true_sorted = y_true[desc_score_indices]
    
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)
    
    total_pos = np.sum(y_true)
    total_neg = len(y_true) - total_pos
    
    tpr_values = tps / total_pos
    fpr_values = fps / total_neg
    
    tpr_values = np.insert(tpr_values, 0, 0)
    fpr_values = np.insert(fpr_values, 0, 0)
    
    auc_score = np.trapz(tpr_values, fpr_values)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_values, tpr_values, label=f'ROC Curve (AUC = {auc_score:.4f})', color='darkorange', lw=2)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Đường ngẫu nhiên
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity/Recall)')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()