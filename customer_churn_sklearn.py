import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
import os

warnings.filterwarnings('ignore')

# 设置中文字体和图表样式
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# 1. 数据加载
print("=" * 50)
print("1. 数据加载与探索性分析")
print("=" * 50)


def load_and_explore_data(filepath):
    # 检查文件是否存在
    if not os.path.exists(filepath):
        print(f"错误：文件不存在 - {filepath}")
        print("请检查文件路径和文件名是否正确")
        print(f"当前工作目录: {os.getcwd()}")
        return None

    # 加载数据
    df = pd.read_csv(filepath)
    print(f"✓ 成功加载数据集: {filepath}")
    print(f"数据集形状: {df.shape}")
    print(f"\n前5行数据:")
    print(df.head())

    print(f"\n数据基本信息:")
    print(df.info())

    print(f"\n描述性统计:")
    print(df.describe())

    print(f"\n缺失值统计:")
    print(df.isnull().sum())

    # 目标变量分布
    print(f"\n目标变量分布:")
    churn_counts = df['Churn'].value_counts()
    churn_percentage = df['Churn'].value_counts(normalize=True) * 100
    print(pd.DataFrame({'数量': churn_counts, '百分比': churn_percentage}))

    return df


# 2. 数据预处理
print("\n" + "=" * 50)
print("2. 数据预处理")
print("=" * 50)


def preprocess_data(df):
    #数据清洗和预处理
    if df is None:
        return None, None, None

    df_clean = df.copy()

    # 删除客户ID（对预测无用）
    df_clean = df_clean.drop('customerID', axis=1)

    # 处理TotalCharges中的空白字符串（转换为数值型）
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')

    # 检查数值型列的缺失值
    print("数值列缺失值统计:")
    print(df_clean.select_dtypes(include=[np.number]).isnull().sum())

    # 填充缺失值（使用中位数）
    df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median(), inplace=True)

    # 分离特征和目标变量
    X = df_clean.drop('Churn', axis=1)
    y = df_clean['Churn']

    # 将目标变量编码为0/1
    y_encoded = LabelEncoder().fit_transform(y)

    return X, y_encoded, df_clean


# 3. 特征工程
print("\n" + "=" * 50)
print("3. 特征工程")
print("=" * 50)


def feature_engineering(X, y):
    #特征编码和转换
    if X is None or y is None:
        return None, None, None, None

    # 识别特征类型
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()

    print(f"类别型特征: {categorical_features}")
    print(f"数值型特征: {numerical_features}")

    # 创建预处理管道
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)])

    # 应用预处理
    X_processed = preprocessor.fit_transform(X)

    # 获取特征名称（OneHot编码后）
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_features = cat_encoder.get_feature_names_out(categorical_features)
    all_feature_names = np.concatenate([numerical_features, cat_features])

    return X_processed, y, all_feature_names, preprocessor


# 4. 数据分割与平衡
print("\n" + "=" * 50)
print("4. 数据分割与平衡处理")
print("=" * 50)


def split_and_balance_data(X, y, test_size=0.2, random_state=42):
    #分割数据集并处理类别不平衡
    if X is None or y is None:
        return None, None, None, None

    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    print(f"训练集形状: {X_train.shape}")
    print(f"测试集形状: {X_test.shape}")
    print(f"训练集类别分布: {np.bincount(y_train)}")
    print(f"测试集类别分布: {np.bincount(y_test)}")

    # 使用SMOTE处理训练集的不平衡问题
    smote = SMOTE(random_state=random_state)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    print(f"\n平衡后训练集形状: {X_train_balanced.shape}")
    print(f"平衡后类别分布: {np.bincount(y_train_balanced)}")

    return X_train_balanced, X_test, y_train_balanced, y_test


# 5. 模型训练与评估
print("\n" + "=" * 50)
print("5. 模型训练与评估")
print("=" * 50)


def train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_names):
    #训练多个模型并评估性能
    if X_train is None or X_test is None:
        return {}

    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    }

    results = {}

    for name, model in models.items():
        print(f"\n训练 {name}...")

        # 训练模型
        model.fit(X_train, y_train)

        # 预测
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        # 评估指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        if y_pred_proba is not None:
            auc = roc_auc_score(y_test, y_pred_proba)
        else:
            auc = None

        # 交叉验证
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')

        # 保存结果
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }

        print(f"准确率: {accuracy:.4f}")
        print(f"精确率: {precision:.4f}")
        print(f"召回率: {recall:.4f}")
        print(f"F1分数: {f1:.4f}")
        if auc:
            print(f"AUC: {auc:.4f}")
        print(f"5折交叉验证F1均值: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

        # 分类报告
        print(f"\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['未流失', '已流失']))

    return results


# 6. 可视化分析
def visualize_results(results, X_test, y_test, feature_names=None):
    #创建可视化图表
    if not results:
        print("没有可用的结果进行可视化")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 模型性能对比柱状图
    ax = axes[0, 0]
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    model_names = list(results.keys())

    x = np.arange(len(model_names))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in model_names]
        ax.bar(x + i * width - width * 1.5, values, width, label=metric)

    ax.set_xlabel('模型')
    ax.set_ylabel('分数')
    ax.set_title('模型性能对比')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. ROC曲线
    ax = axes[0, 1]
    for name, result in results.items():
        if result['auc'] is not None:
            model = result['model']
            if hasattr(model, "predict_proba"):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC={result["auc"]:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('假正率')
    ax.set_ylabel('真正率')
    ax.set_title('ROC曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. 混淆矩阵热力图（最佳模型）
    ax = axes[0, 2]
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    best_model = results[best_model_name]['model']
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['未流失', '已流失'],
                yticklabels=['未流失', '已流失'])
    ax.set_xlabel('预测标签')
    ax.set_ylabel('真实标签')
    ax.set_title(f'{best_model_name}混淆矩阵')

    # 4. 特征重要性（如果模型支持）
    ax = axes[1, 0]
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        if hasattr(rf_model, 'feature_importances_') and feature_names is not None:
            # 限制显示前20个重要特征
            importances = rf_model.feature_importances_
            indices = np.argsort(importances)[-20:]

            ax.barh(range(len(indices)), importances[indices])
            ax.set_yticks(range(len(indices)))
            if feature_names is not None and len(feature_names) == len(importances):
                ax.set_yticklabels([feature_names[i] for i in indices])
            ax.set_xlabel('特征重要性')
            ax.set_title('随机森林特征重要性（前20）')

    # 5. 精确率-召回率曲线
    ax = axes[1, 1]
    for name, result in results.items():
        model = result['model']
        if hasattr(model, "predict_proba"):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba)
            ax.plot(recall_vals, precision_vals, lw=2, label=name)

    ax.set_xlabel('召回率')
    ax.set_ylabel('精确率')
    ax.set_title('精确率-召回率曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 6. 交叉验证分数比较
    ax = axes[1, 2]
    cv_means = [results[name]['cv_mean'] for name in model_names]
    cv_stds = [results[name]['cv_std'] for name in model_names]

    ax.bar(model_names, cv_means, yerr=cv_stds, capsize=5, alpha=0.7)
    ax.set_xlabel('模型')
    ax.set_ylabel('交叉验证F1分数')
    ax.set_title('5折交叉验证性能')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 创建results文件夹（如果不存在）
    results_dir = 'results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    plt.savefig(f'{results_dir}/model_performance_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()


# 7. 主程序
def main():
    #主函数：执行完整的机器学习流水线
    # 数据文件路径 - 修改为您的桌面路径
    data_file = r'C:\Users\25452\Desktop\WA_Fn-UseC_-Telco-Customer-Churn.csv'

    print(f"正在加载数据集: {data_file}")
    print("-" * 50)

    try:
        # 1. 加载数据
        df = load_and_explore_data(data_file)

        if df is None:
            print("\n数据加载失败，请检查:")
            print(f"1. 文件路径是否正确: {data_file}")
            print("2. 文件名是否准确 (默认: WA_Fn-UseC_-Telco-Customer-Churn.csv)")
            print("3. 文件是否存在于指定路径")
            return

        # 2. 预处理
        X, y, df_clean = preprocess_data(df)

        if X is None:
            print("数据预处理失败")
            return

        # 3. 特征工程
        X_processed, y, feature_names, preprocessor = feature_engineering(X, y)

        if X_processed is None:
            print("特征工程失败")
            return

        # 4. 数据分割与平衡
        X_train, X_test, y_train, y_test = split_and_balance_data(X_processed, y)

        if X_train is None:
            print("数据分割失败")
            return

        # 5. 模型训练与评估
        results = train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_names)

        # 6. 可视化
        visualize_results(results, X_test, y_test, feature_names)

        # 7. 保存最佳模型
        if results:
            best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
            best_model = results[best_model_name]['model']

            print("\n" + "=" * 50)
            print(f"最佳模型: {best_model_name}")
            print(f"最佳F1分数: {results[best_model_name]['f1']:.4f}")
            print("=" * 50)

            # 创建models文件夹（如果不存在）
            models_dir = 'models'
            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            # 保存模型供后续使用
            import joblib
            joblib.dump(best_model, f'{models_dir}/best_churn_model.pkl')
            joblib.dump(preprocessor, f'{models_dir}/data_preprocessor.pkl')
            print(f"模型已保存为 '{models_dir}/best_churn_model.pkl'")
            print(f"预处理器已保存为 '{models_dir}/data_preprocessor.pkl'")

        print("\n" + "=" * 50)
        print("项目执行完成!")
        print("=" * 50)

    except Exception as e:
        print(f"\n运行过程中发生错误: {e}")
        print("\n请检查:")
        print("1. 是否安装了所有必要的库（运行: pip install -r requirements.txt）")
        print("2. 文件路径是否正确")
        print("3. 数据集格式是否正确")

        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()