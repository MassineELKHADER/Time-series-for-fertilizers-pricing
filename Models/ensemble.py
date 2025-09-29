import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Assuming xgb_preds, sarimax_preds, and y_test are already defined in your notebook

def ensemble_predictions(alpha, sarimax_preds, xgb_preds):
    """
    Calculate the ensemble predictions based on given alpha.

    :param alpha: Weight for the XGBoost predictions.
    :param sarimax_preds: Predictions from the SARIMAX model.
    :param xgb_preds: Predictions from the XGBoost model.
    :return: Combined ensemble predictions.
    """
    beta = 1 - alpha
    return alpha * np.array(xgb_preds) + beta * np.array(sarimax_preds)

def calculate_rmse(y_true, sarimax_preds, xgb_preds, alpha):
    """
    Calculate RMSE for ensemble predictions based on alpha.

    :param y_true: Actual values of the test data.
    :param sarimax_preds: Predictions from the SARIMAX model.
    :param xgb_preds: Predictions from the XGBoost model.
    :param alpha: Weight for the XGBoost predictions.
    :return: RMSE of the ensemble predictions.
    """
    ensemble_preds = ensemble_predictions(alpha, sarimax_preds, xgb_preds)
    return np.sqrt(mean_squared_error(y_true, ensemble_preds))


def plot_rmse_vs_alpha(y_true, sarimax_preds, xgb_preds, optimal_alpha):
    """
    Plot RMSE as a function of alpha to show where the RMSE is minimized.

    :param y_true: Actual values of the test data.
    :param sarimax_preds: Predictions from the SARIMAX model.
    :param xgb_preds: Predictions from the XGBoost model.
    :param optimal_alpha: The optimized alpha value found earlier.
    """
    alphas = np.linspace(0, 1, 100)  # Alpha values from 0 to 1
    rmses = [calculate_rmse(y_true, sarimax_preds, xgb_preds, alpha) for alpha in alphas]

    plt.figure(figsize=(10, 6))
    plt.plot(alphas, rmses, label='RMSE vs Alpha')
    plt.axvline(x=optimal_alpha, color='red', linestyle='--', label=f'Optimal Alpha = {optimal_alpha:.3f}')
    plt.xlabel('Alpha (Weight for XGBoost)')
    plt.ylabel('RMSE')
    plt.title('RMSE as a Function of Alpha')
    plt.legend()
    plt.grid(True)
    plt.show()

def mse_loss(weights, y_true, sarimax_preds, xgb_preds):
    """
    Calculate the Mean Squared Error loss for the ensemble predictions.
    
    :param weights: List containing alpha.
    :param y_true: Actual values.
    :param sarimax_preds: Predictions from the SARIMAX model.
    :param xgb_preds: Predictions from the XGBoost model.
    :return: MSE of the ensemble predictions.
    """
    alpha = weights[0]
    ensemble_preds = ensemble_predictions(alpha, sarimax_preds, xgb_preds)
    return np.mean((y_true - ensemble_preds) ** 2)

def optimize_weights(y_test, sarimax_preds, xgb_preds):
    """
    Optimize weights for ensemble predictions to minimize MSE.

    :param y_test: Actual values.
    :param sarimax_preds: Predictions from the SARIMAX model.
    :param xgb_preds: Predictions from the XGBoost model.
    :return: Optimized alpha and beta.
    """
    # Initial guess for alpha
    initial_guess = [0.5]

    # Bounds for alpha
    bounds = [(0, 1)]

    # Optimize weights to minimize MSE
    result = minimize(mse_loss, initial_guess, args=(y_test, sarimax_preds, xgb_preds), bounds=bounds, method='L-BFGS-B')

    optimal_alpha = result.x[0]
    return optimal_alpha, 1 - optimal_alpha

def plot_ensemble_predictions(dates, y_true, ensemble_preds, title='Ensemble Model Predictions'):
    """
    Plot the ensemble predictions against the actual values and the prediction errors.

    :param dates: Dates corresponding to the test data.
    :param y_true: Actual values of the test data.
    :param ensemble_preds: Predictions from the ensemble model.
    :param title: Title for the plot.
    """
    # Calculate errors (residuals)
    errors = y_true - ensemble_preds
    
    # Create two subplots: one for predictions and one for errors
    fig, ax = plt.subplots(2, 1, figsize=(14, 12))

    # Plot actual vs predicted values
    ax[0].plot(dates, y_true, color='red', label='Actual Price')
    ax[0].plot(dates, ensemble_preds, color='blue', linestyle='dashed', label='Ensemble Predicted Price')
    ax[0].set_title(title)
    ax[0].set_xlabel('Date')
    ax[0].set_ylabel('Price')
    ax[0].legend()

    # Plot prediction errors
    ax[1].plot(dates, errors, color='purple', linestyle='-', label='Prediction Error')
    ax[1].axhline(0, color='black', linewidth=0.8, linestyle='--')  # Reference line at 0
    ax[1].set_title('Prediction Errors (Actual - Predicted)')
    ax[1].set_xlabel('Date')
    ax[1].set_ylabel('Error')
    ax[1].legend()

    # Adjust layout to prevent overlap
    plt.tight_layout()
    plt.show()
