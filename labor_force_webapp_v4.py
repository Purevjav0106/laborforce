
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Labor Force Survey ML Lab",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Labor Force Survey ML Lab")
st.caption("Interactive web app for model comparison, variable selection, and visual analysis of labor force participation.")

# -----------------------------
# CONSTANTS
# -----------------------------
DATA_PATH = "кейс.xlsx"
TARGET = "workforce"

REGION_COLS = ["ulaanbaatar", "province_capital", "soum_capital", "countryside"]
EDU_COLS = ["no_highschool", "highschool", "bachelors", "above_bachelors"]

REGION_REFERENCE = "countryside"
EDU_REFERENCE = "above_bachelors"

COLUMN_DESCRIPTIONS = {
    "workforce": "1 = in workforce, 0 = not in workforce",
    "sex": "0 = female, 1 = male",
    "age": "Age in years",
    "marriage_status": "Encoded numeric status",
    "handicapped": "0 = no, 1 = yes",
    "ulaanbaatar": "1 = Ulaanbaatar",
    "province_capital": "1 = Province capital",
    "soum_capital": "1 = Soum capital",
    "countryside": "1 = Countryside",
    "no_highschool": "1 = No high school",
    "highschool": "1 = High school",
    "bachelors": "1 = Bachelor's degree",
    "above_bachelors": "1 = Above bachelor's degree",
}

# -----------------------------
# DATA LOADER
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_excel(DATA_PATH)
    df = df.dropna(how="all").copy()

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

df = load_data()

# -----------------------------
# FULL DATA VIEW (TOP SECTION)
# -----------------------------
st.header("Dataset used in this analysis")

with st.expander("View full dataset"):
    st.write("This is the full dataset currently loaded in the application.")
    st.dataframe(df, use_container_width=True)


# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Settings")

show_dataset = st.sidebar.checkbox("Show dataset preview", value=False)
test_size = st.sidebar.slider("Test size", 0.10, 0.50, 0.30, 0.05)
random_state = st.sidebar.number_input("Random state", min_value=1, max_value=9999, value=42)
use_reference_dummies = st.sidebar.checkbox(
    "Automatically drop reference dummies for logistic-style interpretation",
    value=True,
    help="If you select all region dummies or all education dummies, the app drops one reference column to avoid the dummy variable trap in logistic regression."
)

st.sidebar.subheader("Age handling")
age_mode = st.sidebar.selectbox(
    "How to use age",
    ["Raw age", "Standardized age only", "Age groups", "Age + age squared"],
    index=0,
    help="Age can dominate tree-based feature importance because it is continuous and very predictive. Age groups or permutation importance can make comparisons fairer."
)

importance_method = st.sidebar.selectbox(
    "Variable importance method",
    ["Model-based", "Permutation importance"],
    index=1,
    help="Permutation importance is usually fairer when comparing continuous variables like age against dummy variables."
)

all_features = [c for c in df.columns if c != TARGET]
default_features = ["sex", "age", "marriage_status", "handicapped",
                    "ulaanbaatar", "province_capital", "soum_capital",
                    "no_highschool", "highschool", "bachelors"]

selected_features = st.sidebar.multiselect(
    "Choose predictor variables",
    options=all_features,
    default=default_features
)

selected_models = st.sidebar.multiselect(
    "Choose models to compare",
    options=["Logistic Regression", "Random Forest", "SVM"],
    default=["Logistic Regression", "Random Forest", "SVM"]
)

# Logistic controls
st.sidebar.subheader("Logistic Regression options")
penalty = st.sidebar.selectbox("Penalty", ["l2", "l1", "none"], index=0)
C_value = st.sidebar.slider("C (inverse regularization)", 0.01, 10.0, 1.00, 0.01)
solver_option = st.sidebar.selectbox("Solver", ["lbfgs", "liblinear", "saga"], index=0)

# RF controls
st.sidebar.subheader("Random Forest options")
rf_trees = st.sidebar.slider("Number of trees", 50, 500, 200, 10)
rf_depth = st.sidebar.selectbox("Max depth", [None, 3, 5, 8, 12, 20], index=0)

# SVM controls
st.sidebar.subheader("SVM options")
svm_C = st.sidebar.slider("SVM C", 0.1, 10.0, 1.0, 0.1)
svm_kernel = st.sidebar.selectbox("SVM kernel", ["rbf", "linear"], index=0)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def maybe_drop_reference_categories(feature_list):
    feature_list = feature_list.copy()

    region_selected = set(REGION_COLS).issubset(set(feature_list))
    edu_selected = set(EDU_COLS).issubset(set(feature_list))

    dropped = []

    if use_reference_dummies and region_selected and REGION_REFERENCE in feature_list:
        feature_list.remove(REGION_REFERENCE)
        dropped.append(REGION_REFERENCE)

    if use_reference_dummies and edu_selected and EDU_REFERENCE in feature_list:
        feature_list.remove(EDU_REFERENCE)
        dropped.append(EDU_REFERENCE)

    return feature_list, dropped


def add_age_features(X):
    X = X.copy()
    if "age" not in X.columns:
        return X

    if age_mode == "Raw age":
        return X

    if age_mode == "Standardized age only":
        # Scaling happens in the pipeline for LR/SVM, but keep raw feature name visible
        return X

    if age_mode == "Age groups":
        age_bins = [14, 24, 34, 44, 54, 64, 74, 120]
        age_labels = ["15-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
        age_group = pd.cut(X["age"], bins=age_bins, labels=age_labels)
        age_dummies = pd.get_dummies(age_group, prefix="age_group", drop_first=True)
        X = X.drop(columns=["age"])
        X = pd.concat([X, age_dummies], axis=1)
        return X

    if age_mode == "Age + age squared":
        X["age_squared"] = X["age"] ** 2
        return X

    return X


def build_model(model_name):
    if model_name == "Logistic Regression":
        chosen_penalty = None if penalty == "none" else penalty
        chosen_solver = solver_option

        if penalty == "l1" and solver_option == "lbfgs":
            chosen_solver = "liblinear"

        model = LogisticRegression(
            penalty=chosen_penalty,
            C=C_value,
            solver=chosen_solver,
            max_iter=3000,
            random_state=random_state
        )
        needs_scaling = True

    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=rf_trees,
            max_depth=rf_depth,
            random_state=random_state,
            n_jobs=-1
        )
        needs_scaling = False

    elif model_name == "SVM":
        model = SVC(
            C=svm_C,
            kernel=svm_kernel,
            probability=True,
            random_state=random_state
        )
        needs_scaling = True

    else:
        raise ValueError("Unknown model")

    steps = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))

    return Pipeline(steps)


def get_scores(model_pipe, X_test):
    if hasattr(model_pipe, "predict_proba"):
        return model_pipe.predict_proba(X_test)[:, 1]
    if hasattr(model_pipe, "decision_function"):
        raw = model_pipe.decision_function(X_test)
        raw = np.asarray(raw, dtype=float)
        if np.max(raw) == np.min(raw):
            return np.repeat(0.5, len(raw))
        return (raw - np.min(raw)) / (np.max(raw) - np.min(raw))
    return None


def cap_curve_data(y_true, y_score):
    cap_df = pd.DataFrame({"y_true": y_true.reset_index(drop=True), "y_score": y_score})
    cap_df = cap_df.sort_values("y_score", ascending=False).reset_index(drop=True)
    cap_df["cum_positive"] = cap_df["y_true"].cumsum()
    total_positive = cap_df["y_true"].sum()
    if total_positive == 0:
        cap_df["cum_positive_rate"] = 0
    else:
        cap_df["cum_positive_rate"] = cap_df["cum_positive"] / total_positive
    cap_df["population_percentage"] = np.arange(1, len(cap_df) + 1) / len(cap_df)
    return cap_df


def jitter(values, amount=0.03):
    rng = np.random.default_rng(42)
    return values + rng.uniform(-amount, amount, size=len(values))


def feature_importance_table(trained_pipe, feature_names, model_name, X_test=None, y_test=None):
    model = trained_pipe.named_steps["model"]

    if importance_method == "Permutation importance" and X_test is not None and y_test is not None:
        pi = permutation_importance(
            trained_pipe,
            X_test,
            y_test,
            n_repeats=10,
            random_state=random_state,
            scoring="accuracy"
        )
        out = pd.DataFrame({
            "feature": feature_names,
            "importance": pi.importances_mean,
            "importance_std": pi.importances_std
        }).sort_values("importance", ascending=False)
        return out

    if model_name == "Logistic Regression":
        coefs = model.coef_[0]
        out = pd.DataFrame({
            "feature": feature_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs)
        }).sort_values("abs_coefficient", ascending=False)
        return out

    if model_name == "Random Forest":
        importances = model.feature_importances_
        out = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)
        return out

    if model_name == "SVM" and hasattr(model, "coef_"):
        coefs = model.coef_[0]
        out = pd.DataFrame({
            "feature": feature_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs)
        }).sort_values("abs_coefficient", ascending=False)
        return out

    return None


def plot_binary_target_relationship(df_plot, x_var, y_var):
    x_is_low_card = df_plot[x_var].nunique(dropna=True) <= 12
    x_is_binary = df_plot[x_var].nunique(dropna=True) <= 2

    plot_choice = st.selectbox(
        "Choose a better plot for a binary target",
        [
            "Workforce rate by category / bin",
            "Distribution of X by workforce group",
            "Jittered binary scatter",
            "Contingency table"
        ]
    )

    if plot_choice == "Workforce rate by category / bin":
        fig, ax = plt.subplots()

        if x_is_low_card:
            rate = df_plot.groupby(x_var, dropna=False)[y_var].mean()
            count = df_plot.groupby(x_var, dropna=False)[y_var].size()
            ax.bar(rate.index.astype(str), rate.values)
            ax.set_xlabel(x_var)
            ax.set_ylabel(f"Mean {y_var}")
            ax.set_title(f"{y_var} rate by {x_var}")
            st.pyplot(fig)

            show_tbl = pd.DataFrame({
                x_var: rate.index.astype(str),
                "workforce_rate": rate.values,
                "count": count.values
            })
            st.dataframe(show_tbl, use_container_width=True)
        else:
            temp = df_plot[[x_var, y_var]].dropna().copy()
            temp["x_bin"] = pd.cut(temp[x_var], bins=10)
            rate = temp.groupby("x_bin", observed=False)[y_var].mean()
            count = temp.groupby("x_bin", observed=False)[y_var].size()
            ax.plot(rate.index.astype(str), rate.values, marker="o")
            ax.set_xlabel(f"{x_var} bins")
            ax.set_ylabel(f"Mean {y_var}")
            ax.set_title(f"{y_var} rate across {x_var} bins")
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)

            show_tbl = pd.DataFrame({
                "bin": rate.index.astype(str),
                "workforce_rate": rate.values,
                "count": count.values
            })
            st.dataframe(show_tbl, use_container_width=True)

    elif plot_choice == "Distribution of X by workforce group":
        fig, ax = plt.subplots()
        temp = df_plot[[x_var, y_var]].dropna().copy()
        g0 = temp.loc[temp[y_var] == 0, x_var]
        g1 = temp.loc[temp[y_var] == 1, x_var]

        if x_is_low_card:
            ct = pd.crosstab(temp[x_var], temp[y_var], normalize="index")
            ct.plot(kind="bar", ax=ax)
            ax.set_xlabel(x_var)
            ax.set_ylabel("Proportion")
            ax.set_title(f"Workforce composition by {x_var}")
            st.pyplot(fig)
            st.dataframe(ct, use_container_width=True)
        else:
            ax.hist(g0, bins=20, alpha=0.6, label=f"{y_var}=0")
            ax.hist(g1, bins=20, alpha=0.6, label=f"{y_var}=1")
            ax.set_xlabel(x_var)
            ax.set_ylabel("Count")
            ax.set_title(f"Distribution of {x_var} by workforce group")
            ax.legend()
            st.pyplot(fig)

    elif plot_choice == "Jittered binary scatter":
        fig, ax = plt.subplots()
        x_vals = df_plot[x_var].astype(float).copy()
        y_vals = jitter(df_plot[y_var].astype(float).values, amount=0.03)
        if x_is_binary:
            x_vals = jitter(x_vals.values, amount=0.03)
        ax.scatter(x_vals, y_vals, alpha=0.15)
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.set_title(f"Jittered plot: {y_var} vs {x_var}")
        st.pyplot(fig)

    elif plot_choice == "Contingency table":
        if x_is_low_card:
            ct = pd.crosstab(df_plot[x_var], df_plot[y_var], margins=True)
            ct_prop = pd.crosstab(df_plot[x_var], df_plot[y_var], normalize="index")
            st.subheader("Counts")
            st.dataframe(ct, use_container_width=True)
            st.subheader("Row proportions")
            st.dataframe(ct_prop, use_container_width=True)
        else:
            st.info("Contingency tables work best when the X variable has a small number of categories.")


# -----------------------------
# DATA SUMMARY
# -----------------------------
top_left, top_mid, top_right = st.columns(3)
top_left.metric("Rows", f"{len(df):,}")
top_mid.metric("Columns", len(df.columns))
top_right.metric("Workforce rate", f"{df[TARGET].mean() * 100:.1f}%")

with st.expander("Variable definitions"):
    desc_df = pd.DataFrame({
        "variable": list(COLUMN_DESCRIPTIONS.keys()),
        "meaning": list(COLUMN_DESCRIPTIONS.values())
    })
    st.dataframe(desc_df, use_container_width=True)

if show_dataset:
    st.subheader("Dataset preview")
    st.dataframe(df.head(25), use_container_width=True)

# -----------------------------
# MODELING
# -----------------------------
st.header("1) Model comparison")

if len(selected_features) == 0:
    st.warning("Please choose at least one predictor variable.")
    st.stop()

if len(selected_models) == 0:
    st.warning("Please choose at least one model.")
    st.stop()

model_features, dropped_refs = maybe_drop_reference_categories(selected_features)

if dropped_refs:
    st.info(
        "Reference categories dropped automatically for cleaner logistic-style interpretation: "
        + ", ".join(dropped_refs)
    )

X = df[model_features].copy()
X = add_age_features(X)
y = df[TARGET].astype(int).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

results = []
trained_models = {}

for model_name in selected_models:
    pipe = build_model(model_name)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_score = get_scores(pipe, X_test)

    row = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    if y_score is not None:
        row["roc_auc"] = roc_auc_score(y_test, y_score)

    results.append(row)
    trained_models[model_name] = {
        "pipe": pipe,
        "y_pred": y_pred,
        "y_score": y_score
    }

results_df = pd.DataFrame(results).sort_values(
    by=["accuracy", "roc_auc"] if "roc_auc" in pd.DataFrame(results).columns else ["accuracy"],
    ascending=False
).reset_index(drop=True)

st.subheader("Leaderboard")
st.dataframe(
    results_df.style.format({
        "accuracy": "{:.3f}",
        "precision": "{:.3f}",
        "recall": "{:.3f}",
        "f1": "{:.3f}",
        "roc_auc": "{:.3f}",
    }),
    use_container_width=True
)

best_model_name = results_df.loc[0, "model"]
st.success(f"Best current model by leaderboard order: {best_model_name}")

if "age" in selected_features:
    st.caption(
        "If age is dominating variable importance, that is usually because it is genuinely predictive and, for tree models, "
        "because continuous variables often get more split opportunities than dummies. "
        "Using permutation importance or Age groups usually gives a fairer comparison."
    )

# -----------------------------
# DETAILED MODEL VIEW
# -----------------------------
st.header("2) Detailed diagnostics")

diagnostic_model = st.selectbox(
    "Choose a model for detailed plots",
    options=selected_models,
    index=selected_models.index(best_model_name) if best_model_name in selected_models else 0
)

chosen = trained_models[diagnostic_model]
chosen_pipe = chosen["pipe"]
chosen_pred = chosen["y_pred"]
chosen_score = chosen["y_score"]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Confusion matrix")
    fig_cm, ax_cm = plt.subplots()
    ConfusionMatrixDisplay.from_estimator(chosen_pipe, X_test, y_test, ax=ax_cm)
    st.pyplot(fig_cm)

with col2:
    st.subheader("CAP curve")
    if chosen_score is not None:
        cap_df = cap_curve_data(y_test, chosen_score)
        fig_cap, ax_cap = plt.subplots()
        ax_cap.plot(cap_df["population_percentage"], cap_df["cum_positive_rate"], label="Model")
        ax_cap.plot([0, 1], [0, 1], linestyle="--", label="Random")
        ax_cap.set_xlabel("Population %")
        ax_cap.set_ylabel("Cumulative Positive %")
        ax_cap.legend()
        st.pyplot(fig_cap)
    else:
        st.info("CAP curve is not available for this model.")

col3, col4 = st.columns(2)

with col3:
    st.subheader("ROC curve")
    if chosen_score is not None:
        fig_roc, ax_roc = plt.subplots()
        RocCurveDisplay.from_estimator(chosen_pipe, X_test, y_test, ax=ax_roc)
        st.pyplot(fig_roc)
    else:
        st.info("ROC curve is not available for this model.")

with col4:
    st.subheader("Precision-recall curve")
    if chosen_score is not None:
        fig_pr, ax_pr = plt.subplots()
        PrecisionRecallDisplay.from_estimator(chosen_pipe, X_test, y_test, ax=ax_pr)
        st.pyplot(fig_pr)
    else:
        st.info("Precision-recall curve is not available for this model.")

# -----------------------------
# FEATURE IMPORTANCE / COEFS
# -----------------------------
st.header("3) Variable importance")

importance_df = feature_importance_table(chosen_pipe, X.columns.tolist(), diagnostic_model, X_test, y_test)

if importance_df is not None:
    st.dataframe(importance_df.head(20), use_container_width=True)

    fig_imp, ax_imp = plt.subplots()
    plot_df = importance_df.head(10).iloc[::-1]

    if "importance" in plot_df.columns:
        ax_imp.barh(plot_df["feature"], plot_df["importance"])
        ax_imp.set_xlabel("Importance")
    else:
        ax_imp.barh(plot_df["feature"], plot_df["abs_coefficient"])
        ax_imp.set_xlabel("Absolute coefficient")

    ax_imp.set_ylabel("Feature")
    ax_imp.set_title(f"Top variables: {diagnostic_model}")
    st.pyplot(fig_imp)
else:
    st.info("This model does not provide a simple feature-importance table in this setup.")

# -----------------------------
# LOGISTIC EXTRA SECTIONS
# -----------------------------
if "Logistic Regression" in selected_models:
    st.header("4) Logistic regression extras")

    logistic_pipe = trained_models["Logistic Regression"]["pipe"]

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Top logistic coefficients")
        log_imp = feature_importance_table(
            logistic_pipe,
            X.columns.tolist(),
            "Logistic Regression",
            X_test,
            y_test
        )
        if log_imp is not None:
            st.dataframe(log_imp.head(15), use_container_width=True)

    with c2:
        st.subheader("Optimization comparison")
        alt_lr = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, solver="lbfgs", random_state=random_state))
        ])
        gd_lr = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SGDClassifier(loss="log_loss", max_iter=3000, random_state=random_state))
        ])

        alt_lr.fit(X_train, y_train)
        gd_lr.fit(X_train, y_train)

        st.write(f"Newton-style logistic (lbfgs) accuracy: **{accuracy_score(y_test, alt_lr.predict(X_test)):.3f}**")
        st.write(f"Gradient-descent logistic accuracy: **{accuracy_score(y_test, gd_lr.predict(X_test)):.3f}**")

    st.subheader("Multicollinearity demo")
    X_multi = X_train.copy()

    if X_multi.shape[1] >= 1:
        base_col = X_multi.columns[0]
        X_multi["correlated_feature_demo"] = X_multi[base_col] * 0.95

        demo_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=random_state))
        ])
        demo_pipe.fit(X_multi, y_train)

        original_model = logistic_pipe.named_steps["model"]
        demo_model = demo_pipe.named_steps["model"]

        st.write(f"Original first coefficient ({base_col}): **{original_model.coef_[0][0]:.4f}**")
        st.write(f"With correlated feature added: **{demo_model.coef_[0][0]:.4f}**")
        st.caption("A noticeable coefficient change after adding a highly correlated feature is a sign of multicollinearity sensitivity.")

# -----------------------------
# VISUAL ANALYSIS
# -----------------------------
st.header("5) Variable relationships and graphs")

tab1, tab2, tab3 = st.tabs(["Relationship plots", "Correlation heatmap", "Summary table"])

with tab1:
    x_var = st.selectbox("X variable", options=df.columns, index=df.columns.get_loc("age") if "age" in df.columns else 0)
    y_var = st.selectbox("Y variable", options=df.columns, index=df.columns.get_loc(TARGET))

    y_is_binary = df[y_var].dropna().nunique() <= 2

    if y_is_binary:
        plot_binary_target_relationship(df, x_var, y_var)
    else:
        graph_type = st.selectbox(
            "Choose graph type",
            ["Scatter", "Box plot", "Histogram", "Bar chart of means"]
        )

        fig_rel, ax_rel = plt.subplots()

        if graph_type == "Scatter":
            x_vals = df[x_var].astype(float).copy()
            y_vals = df[y_var].astype(float).copy()

            if df[x_var].nunique() <= 5:
                x_vals = jitter(x_vals.values)
            if df[y_var].nunique() <= 5:
                y_vals = jitter(y_vals.values)

            ax_rel.scatter(x_vals, y_vals, alpha=0.15)
            ax_rel.set_xlabel(x_var)
            ax_rel.set_ylabel(y_var)
            ax_rel.set_title(f"Scatter plot: {y_var} vs {x_var}")

        elif graph_type == "Box plot":
            if df[x_var].nunique() <= 12:
                groups = [df.loc[df[x_var] == val, y_var].dropna() for val in sorted(df[x_var].dropna().unique())]
                labels = [str(val) for val in sorted(df[x_var].dropna().unique())]
                ax_rel.boxplot(groups, labels=labels)
                ax_rel.set_xlabel(x_var)
                ax_rel.set_ylabel(y_var)
                ax_rel.set_title(f"Box plot of {y_var} by {x_var}")
            else:
                st.warning("Box plot works better when the X variable has a small number of categories.")
                plt.close(fig_rel)
                fig_rel = None

        elif graph_type == "Histogram":
            ax_rel.hist(df[x_var].dropna(), bins=30)
            ax_rel.set_xlabel(x_var)
            ax_rel.set_ylabel("Count")
            ax_rel.set_title(f"Histogram: {x_var}")

        elif graph_type == "Bar chart of means":
            if df[x_var].nunique() <= 12:
                means = df.groupby(x_var, dropna=False)[y_var].mean()
                ax_rel.bar(means.index.astype(str), means.values)
                ax_rel.set_xlabel(x_var)
                ax_rel.set_ylabel(f"Mean of {y_var}")
                ax_rel.set_title(f"Average {y_var} by {x_var}")
            else:
                st.warning("Bar chart of means works better when the X variable has a small number of categories.")
                plt.close(fig_rel)
                fig_rel = None

        if fig_rel is not None:
            st.pyplot(fig_rel)

with tab2:
    corr_cols = st.multiselect(
        "Choose variables for correlation matrix",
        options=df.columns.tolist(),
        default=[TARGET, "sex", "age", "marriage_status", "handicapped"]
    )

    if len(corr_cols) >= 2:
        corr_df = df[corr_cols].corr(numeric_only=True)

        fig_hm, ax_hm = plt.subplots(figsize=(8, 6))
        im = ax_hm.imshow(corr_df, aspect="auto")
        ax_hm.set_xticks(range(len(corr_df.columns)))
        ax_hm.set_xticklabels(corr_df.columns, rotation=45, ha="right")
        ax_hm.set_yticks(range(len(corr_df.index)))
        ax_hm.set_yticklabels(corr_df.index)
        ax_hm.set_title("Correlation heatmap")
        plt.colorbar(im)
        st.pyplot(fig_hm)

        st.dataframe(corr_df.style.format("{:.3f}"), use_container_width=True)
    else:
        st.info("Choose at least two variables for a correlation matrix.")

with tab3:
    summary_cols = st.multiselect(
        "Choose variables for summary statistics",
        options=df.columns.tolist(),
        default=[TARGET, "sex", "age", "marriage_status", "handicapped"]
    )
    if len(summary_cols) > 0:
        st.dataframe(df[summary_cols].describe(include="all").T, use_container_width=True)


# -----------------------------
# GROUP IMPORTANCE / DECOMPOSITION
# -----------------------------
st.header("7) Which variable group matters more?")

st.caption(
    "This section compares the predictive contribution of variable blocks such as region and education. "
    "It is useful when you want to answer questions like whether education or region matters more for workforce participation."
)

available_groups = {
    "Region": [c for c in REGION_COLS if c in df.columns],
    "Education": [c for c in EDU_COLS if c in df.columns],
    "Demographics": [c for c in ["sex", "age", "marriage_status", "handicapped"] if c in df.columns],
}

group_rows = []
selected_feature_set = set(model_features)

for group_name, group_cols in available_groups.items():
    present_cols = [c for c in group_cols if c in selected_feature_set]
    group_rows.append({
        "group": group_name,
        "available_columns": ", ".join(group_cols) if group_cols else "(none)",
        "currently_selected_columns": ", ".join(present_cols) if present_cols else "(none)"
    })

st.dataframe(pd.DataFrame(group_rows), use_container_width=True)

decomp_model_name = st.selectbox(
    "Choose model for group comparison",
    options=selected_models,
    index=selected_models.index(best_model_name) if best_model_name in selected_models else 0,
    key="decomp_model_name"
)

base_candidate_cols = [c for c in selected_features if c not in REGION_COLS + EDU_COLS]
default_base_cols = [c for c in ["sex", "age", "marriage_status", "handicapped"] if c in base_candidate_cols]

base_controls = st.multiselect(
    "Choose base/control variables",
    options=base_candidate_cols,
    default=default_base_cols,
    help="These variables stay in every comparison model."
)

compare_region = st.checkbox("Compare region block", value=True)
compare_education = st.checkbox("Compare education block", value=True)

region_block = [c for c in REGION_COLS if c in selected_features]
education_block = [c for c in EDU_COLS if c in selected_features]

comparison_specs = [("Base", base_controls)]

if compare_region and len(region_block) > 0:
    comparison_specs.append(("Base + Region", base_controls + region_block))

if compare_education and len(education_block) > 0:
    comparison_specs.append(("Base + Education", base_controls + education_block))

if compare_region and compare_education and len(region_block) > 0 and len(education_block) > 0:
    comparison_specs.append(("Base + Region + Education", base_controls + region_block + education_block))

comparison_rows = []

for label, feat_list in comparison_specs:
    feat_list = list(dict.fromkeys(feat_list))
    feat_list, _dropped = maybe_drop_reference_categories(feat_list)

    if len(feat_list) == 0:
        continue

    X_cmp = df[feat_list].copy()
    X_cmp = add_age_features(X_cmp)
    y_cmp = df[TARGET].astype(int).copy()

    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_cmp, y_cmp,
        test_size=test_size,
        random_state=random_state,
        stratify=y_cmp
    )

    cmp_pipe = build_model(decomp_model_name)
    cmp_pipe.fit(Xc_train, yc_train)
    yc_pred = cmp_pipe.predict(Xc_test)
    yc_score = get_scores(cmp_pipe, Xc_test)

    row = {
        "model_specification": label,
        "variables_used": ", ".join(X_cmp.columns.tolist()),
        "n_variables": len(X_cmp.columns),
        "accuracy": accuracy_score(yc_test, yc_pred),
        "precision": precision_score(yc_test, yc_pred, zero_division=0),
        "recall": recall_score(yc_test, yc_pred, zero_division=0),
        "f1": f1_score(yc_test, yc_pred, zero_division=0),
    }

    if yc_score is not None:
        row["roc_auc"] = roc_auc_score(yc_test, yc_score)

    comparison_rows.append(row)

if len(comparison_rows) > 0:
    comparison_df = pd.DataFrame(comparison_rows)

    metric_to_compare = st.selectbox(
        "Compare groups using this metric",
        options=["accuracy", "roc_auc", "f1", "precision", "recall"],
        index=1 if "roc_auc" in comparison_df.columns else 0,
        key="metric_to_compare"
    )

    st.subheader("Block comparison table")
    st.dataframe(
        comparison_df.style.format({
            "accuracy": "{:.3f}",
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1": "{:.3f}",
            "roc_auc": "{:.3f}",
        }),
        use_container_width=True
    )

    fig_grp, ax_grp = plt.subplots()
    ax_grp.bar(comparison_df["model_specification"], comparison_df[metric_to_compare])
    ax_grp.set_ylabel(metric_to_compare)
    ax_grp.set_xlabel("Model specification")
    ax_grp.set_title(f"Which variable block improves {metric_to_compare}?")
    plt.xticks(rotation=20)
    st.pyplot(fig_grp)

    st.subheader("Interpretation")
    best_row = comparison_df.sort_values(metric_to_compare, ascending=False).iloc[0]
    st.write(
        f"Using **{decomp_model_name}**, the strongest specification on **{metric_to_compare}** is "
        f"**{best_row['model_specification']}** with a score of **{best_row[metric_to_compare]:.3f}**."
    )

    if "Base + Region + Education" in comparison_df["model_specification"].values:
        lookup = comparison_df.set_index("model_specification")
        base_val = lookup.loc["Base", metric_to_compare] if "Base" in lookup.index else np.nan
        reg_val = lookup.loc["Base + Region", metric_to_compare] if "Base + Region" in lookup.index else np.nan
        edu_val = lookup.loc["Base + Education", metric_to_compare] if "Base + Education" in lookup.index else np.nan
        both_val = lookup.loc["Base + Region + Education", metric_to_compare]

        if pd.notna(base_val):
            st.write(f"Base model: **{base_val:.3f}**")
        if pd.notna(reg_val):
            st.write(f"Adding region changes {metric_to_compare} to **{reg_val:.3f}**.")
        if pd.notna(edu_val):
            st.write(f"Adding education changes {metric_to_compare} to **{edu_val:.3f}**.")
        st.write(f"Adding both blocks gives **{both_val:.3f}**.")

        if pd.notna(reg_val) and pd.notna(edu_val):
            region_gain = reg_val - base_val if pd.notna(base_val) else np.nan
            education_gain = edu_val - base_val if pd.notna(base_val) else np.nan

            if pd.notna(region_gain) and pd.notna(education_gain):
                if education_gain > region_gain:
                    st.success(
                        f"On this metric, **education appears to add more predictive value than region** "
                        f"({education_gain:.3f} vs {region_gain:.3f} improvement over the base model)."
                    )
                elif region_gain > education_gain:
                    st.success(
                        f"On this metric, **region appears to add more predictive value than education** "
                        f"({region_gain:.3f} vs {education_gain:.3f} improvement over the base model)."
                    )
                else:
                    st.info("On this metric, region and education add about the same predictive value.")
else:
    st.info("Choose at least one base variable and one comparison block to run the group comparison.")


# -----------------------------
# DOWNLOADS
# -----------------------------
st.header("6) Downloads")

csv_bytes = results_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download model leaderboard as CSV",
    data=csv_bytes,
    file_name="model_leaderboard.csv",
    mime="text/csv"
)

st.caption(
    "To publish this as a shareable website, upload this app file and your Excel file to GitHub, "
    "then deploy it on Streamlit Community Cloud. That gives you a public link."
)
