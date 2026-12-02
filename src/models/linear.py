from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline

from src.preprocessing import build_preprocessor


def build_linear_model(**options):
    # Regression lineaire
    return make_pipeline(build_preprocessor(**options), LinearRegression())

def build_ridge_model(alpha=1.0, **options):
    # régression linéaire avec pénalité L2 sur les poids
    return make_pipeline(build_preprocessor(**options), Ridge(alpha=alpha))