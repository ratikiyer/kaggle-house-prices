import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from functools import partial
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn import set_config

set_config(transform_output="pandas")

# ── CONSTANTS ─────────────────────────────────────────────────────────────────

sqft_cols = [
	"TotalBsmtSF",
	"1stFlrSF",
	"2ndFlrSF",
	"GarageArea",
	"WoodDeckSF",
	"OpenPorchSF",
	"EnclosedPorch",
	"3SsnPorch",
	"ScreenPorch",
]

features_to_drop = [
	"Alley",
	"LotShape",
	"Utilities",
	"Condition1",
	"Condition2",
	"HouseStyle",
	"RoofMatl",
	"Exterior2nd",
	"ExterCond",
	"BsmtUnfSF",
	"Heating",
	"LowQualFinSF",
	"Functional",
	"GarageType",
	"GarageArea",
	"GarageQual",
	"GarageCond",
	"WoodDeckSF",
	"OpenPorchSF",
	"EnclosedPorch",
	"3SsnPorch",
	"ScreenPorch",
	"PoolArea",
	"PoolQC",
	"Fence",
	"MiscFeature",
	"MiscVal",
	"MSSubClass",
	"BsmtCond",
	"BsmtFinType2",
	"PavedDrive",
]

features_to_ohe = [
	"MSZoning",
	"LandContour",
	"LotConfig",
	"Neighborhood",
	"BldgType",
	"Exterior1st",
	"MasVnrType",
	"Foundation",
	"SaleType",
	"SaleCondition",
]

features_to_ordinal_encode = [
	"RoofStyle",
	"ExterQual",
	"BsmtQual",
	"BsmtExposure",
	"BsmtFinType1",
	"HeatingQC",
	"KitchenQual",
	"FireplaceQu",
	"GarageFinish",
]

ordinal_categories = [
	[0, 1, 2],
	["Po", "Fa", "TA", "Gd", "Ex"],
	["0", "Fa", "TA", "Gd", "Ex"],
	["0", "No", "Mn", "Av", "Gd"],
	["0", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
	["Po", "Fa", "TA", "Gd", "Ex"],
	["Fa", "TA", "Gd", "Ex"],
	["0", "Po", "Fa", "TA", "Gd", "Ex"],
	["0", "Unf", "RFn", "Fin"],
]

features_to_log1p = [
	"MasVnrArea",
	"TotalSF",
]

# ── MAPPINGS ──────────────────────────────────────────────────────────────────

mszoning_mapping = {
	"RL": "R1",
	"RM": "R2",
	"RH": "R2",
	"C (all)": "C",
}

lotconfig_mapping = {
	"FR2": "Other",
	"FR3": "Other",
}

exterior1st_mapping = {
	"WdShing": "Other",
	"Stucco":  "Other",
	"AsbShng": "Other",
	"BrkComm": "Other",
	"Stone":   "Other",
	"AsphShn": "Other",
	"ImStucc": "Other",
	"CBlock":  "Other",
}

foundation_mapping = {
	"Slab":  "Other",
	"Stone": "Other",
	"Wood":  "Other",
}

saletype_mapping = {
	"COD":   "Other",
	"ConLD": "Other",
	"ConLI": "Other",
	"ConLw": "Other",
	"Oth":   "Other",
	"Con":   "Other",
	"CWD":   "Other",
}

salecondition_mapping = {
	"Family":  "Other",
	"Alloca":  "Other",
	"AdjLand": "Other",
}

masvnrtype_mapping = {
	"BrkCmn": "NoMasVnr",
}

roofstyle_mapping = {
	"Gable":   0,
	"Hip":	 1,
	"Flat":	2,
	"Gambrel": 2,
	"Mansard": 2,
	"Shed":	2,
}

# ── CUSTOM TRANSFORMERS ───────────────────────────────────────────────────────

class LotFrontageImputer(BaseEstimator, TransformerMixin):
	def __init__(self, group_col: str, target_col: str):
		self.group_col = group_col
		self.target_col = target_col
		self.medians_ = None

	def fit(self, X: pd.DataFrame, y=None):
		self.medians_ = X.groupby(self.group_col)[self.target_col].median()
		return self

	def transform(self, X: pd.DataFrame) -> pd.DataFrame:
		X = X.copy()
		mask = X[self.target_col].isna()
		X.loc[mask, self.target_col] = X.loc[mask, self.group_col].map(self.medians_)
		return X


class CategoryGrouper(BaseEstimator, TransformerMixin):
	def __init__(self, col: str, remap: dict, fill_value: str):
		self.col = col
		self.remap = remap
		self.fill_value = fill_value

	def fit(self, X: pd.DataFrame, y=None):
		return self

	def transform(self, X: pd.DataFrame) -> pd.DataFrame:
		X = X.copy()
		X[self.col] = X[self.col].replace(self.remap)
		if self.fill_value is not None:
			X[self.col] = X[self.col].fillna(self.fill_value)
		return X

# ── TRANSFORM FUNCTIONS ───────────────────────────────────────────────────────

def compute_total_sqft(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	X = X.copy()
	X["TotalSF"] = X[columns].sum(axis=1)
	return X


def encode_binary_columns(X: pd.DataFrame) -> pd.DataFrame:
	X = X.copy()
	X["Street"] = (X["Street"] == "Pave").astype(int)
	X["Electrical"] = (X["Electrical"] == "SBrkr").astype(int)
	X["CentralAir"] = (X["CentralAir"] == "Y").astype(int)
	X["LandSlope"] = X["LandSlope"].isin(["Mod", "Sev"]).astype(int)
	return X


def drop_columns(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	X = X.copy()
	existing_cols = [col for col in columns if col in X.columns]
	return X.drop(columns=existing_cols)


def log_transform(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	X = X.copy()
	existing_cols = [col for col in columns if col in X.columns]
	X[existing_cols] = X[existing_cols].astype(float)
	X[existing_cols] = np.log1p(X[existing_cols])
	X = X.rename(columns={col: f"log{col}" for col in existing_cols})
	return X


def rename_landslope(X: pd.DataFrame) -> pd.DataFrame:
	X = X.copy()
	return X.rename(columns={"LandSlope": "IsSloped"})

# ── PIPELINE BUILDER ──────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
	return Pipeline(steps=[
		("impute_lotfrontage", LotFrontageImputer(
			group_col="Neighborhood",
			target_col="LotFrontage"
		)),

		("impute", ColumnTransformer(transformers=[
			("impute_median", SimpleImputer(strategy="median"), [
				"GarageYrBlt",
				"BsmtFinSF1",
				"BsmtFinSF2",
				"TotalBsmtSF",
				"BsmtFullBath",
				"BsmtHalfBath",
				"GarageCars",
			]),
			("impute_electrical", SimpleImputer(strategy="constant", fill_value="SBrkr"), [
				"Electrical",
			]),
			("impute_zero", SimpleImputer(strategy="constant", fill_value="0"), [
				"MasVnrArea",
				"BsmtQual",
				"BsmtExposure",
				"BsmtFinType1",
				"FireplaceQu",
				"GarageFinish",
			]),
		], remainder="passthrough", verbose_feature_names_out=False)),

		("mszoning_grouping", CategoryGrouper(col="MSZoning", remap=mszoning_mapping, fill_value=None)),
		("lotconfig_grouping", CategoryGrouper(col="LotConfig", remap=lotconfig_mapping, fill_value=None)),
		("exterior1st_grouping", CategoryGrouper(col="Exterior1st", remap=exterior1st_mapping, fill_value=None)),
		("foundation_grouping", CategoryGrouper(col="Foundation", remap=foundation_mapping, fill_value=None)),
		("saletype_grouping", CategoryGrouper(col="SaleType", remap=saletype_mapping, fill_value=None)),
		("salecondition_grouping", CategoryGrouper(col="SaleCondition", remap=salecondition_mapping, fill_value=None)),
		("masvnrtype_grouping", CategoryGrouper(col="MasVnrType", remap=masvnrtype_mapping, fill_value="NoMasVnr")),
		("roofstyle_grouping", CategoryGrouper(col="RoofStyle", remap=roofstyle_mapping, fill_value=None)),

		("one_hot_encoding", ColumnTransformer(transformers=[
			("ohe", OneHotEncoder(
				drop="first",
				sparse_output=False,
				handle_unknown="ignore"
			), features_to_ohe),
		], remainder="passthrough", verbose_feature_names_out=False)),

		("ordinal_encoding", ColumnTransformer(transformers=[
			("oe", OrdinalEncoder(
				categories=ordinal_categories,
				handle_unknown="use_encoded_value",
				unknown_value=-1
			), features_to_ordinal_encode),
		], remainder="passthrough", verbose_feature_names_out=False)),

		("compute_total_sqft", FunctionTransformer(
			partial(compute_total_sqft, columns=sqft_cols),
			feature_names_out=lambda transformer, names_in: list(names_in) + ["TotalSF"]
		)),

		("encode_binary", FunctionTransformer(
			encode_binary_columns,
			feature_names_out="one-to-one"
		)),

		("rename_landslope", FunctionTransformer(
			rename_landslope,
			feature_names_out=lambda transformer, names_in: [
				"IsSloped" if col == "LandSlope" else col
				for col in names_in
			]
		)),

		("log_transform", FunctionTransformer(
			partial(log_transform, columns=features_to_log1p),
			feature_names_out=lambda transformer, names_in: [
				f"log{col}" if col in features_to_log1p else col
				for col in names_in
			]
		)),

		("drop_columns", FunctionTransformer(
			partial(drop_columns, columns=features_to_drop),
			feature_names_out=lambda transformer, names_in: [
				col for col in names_in if col not in features_to_drop
			]
		)),
	])

# ── DATA LOADING ──────────────────────────────────────────────────────────────
def load_data(train_path: str = "data/train.csv", test_path: str = "data/test.csv", drop_abnormal: bool = False):
	df_train = pd.read_csv(train_path)
	df_test = pd.read_csv(test_path)

	if drop_abnormal:
		df_train = df_train[df_train["SaleCondition"] != "Abnorml"].reset_index(drop=True)
		df_train = df_train[df_train["SaleCondition"] != "Partial"].reset_index(drop=True)

	y_train = np.log1p(df_train["SalePrice"])
	X_train = df_train.drop(columns=["SalePrice"])
	return X_train, y_train, df_test

# ── SUBMISSION ────────────────────────────────────────────────────────────────

def make_submission(model, X_test_transformed: pd.DataFrame, df_test: pd.DataFrame, filename: str = "submission.csv") -> pd.DataFrame:
	y_pred = np.expm1(model.predict(X_test_transformed))
	submission = pd.DataFrame({"Id": df_test["Id"], "SalePrice": y_pred})
	submission.to_csv(filename, index=False)
	print(f"Saved {filename}")
	return submission

# ── DIAGNOSTICS ───────────────────────────────────────────────────────────────

def plot_diagnostics(y_true: pd.Series, y_pred: np.ndarray) -> None:
	residuals = y_true - y_pred

	fig, axes = plt.subplots(2, 2, figsize=(14, 10))

	axes[0, 0].scatter(y_pred, residuals, alpha=0.5)
	axes[0, 0].axhline(0, color="red", linestyle="--")
	axes[0, 0].set_xlabel("Fitted Values")
	axes[0, 0].set_ylabel("Residuals")
	axes[0, 0].set_title("Residuals vs Fitted")

	stats.probplot(residuals, dist="norm", plot=axes[0, 1])
	axes[0, 1].set_title("Q-Q Plot of Residuals")

	axes[1, 0].scatter(y_pred, np.sqrt(np.abs(residuals)), alpha=0.5)
	axes[1, 0].set_xlabel("Fitted Values")
	axes[1, 0].set_ylabel("√|Residuals|")
	axes[1, 0].set_title("Scale-Location")

	axes[1, 1].hist(residuals, bins=50, edgecolor="black")
	axes[1, 1].set_xlabel("Residual")
	axes[1, 1].set_ylabel("Frequency")
	axes[1, 1].set_title("Residual Distribution")

	plt.tight_layout()
	plt.show()


def print_metrics(model, X_transformed: pd.DataFrame, y_true: pd.Series, cv: int = 5) -> None:
	y_pred = model.predict(X_transformed)
	r2 = r2_score(y_true, y_pred)
	rmse = np.sqrt(mean_squared_error(y_true, y_pred))
	cv_scores = cross_val_score(model, X_transformed, y_true, cv=cv, scoring="r2")

	print(f"R²:			      {r2:.4f}")
	print(f"RMSE:		      {rmse:.4f}  (log-price space)")
	print(f"CV R² ({cv}-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")