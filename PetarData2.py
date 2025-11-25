import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import io
import warnings
from datetime import datetime, timedelta
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings('ignore')

class WaterQualityAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Analizador de Calidad del Agua - PETAR")
        self.root.geometry("1400x900")
        
        # Datos de entrada expandidos
        self.input_data = {
            'Concentración (mg/L)': [0, 1, 2, 3, 4, 5],
            'Absorbancia Fosfatos': [0.000, 0.082, 0.120, 0.184, 0.211, 0.323],
            'Absorbancia Nitratos': [0.000, 0.031, 0.053, 0.070, 0.094, 0.151],
            'Turbidez (NTU)': [0.1, 2.5, 4.8, 7.2, 9.5, 12.0],
            'pH': [7.0, 6.8, 6.5, 6.3, 6.1, 5.9]
        }
        
        # Datos de salida expandidos con factores ambientales
        self.output_data = {
            'Muestra': ['Efluente 1', 'Efluente 2', 'Efluente 3', 'Efluente 4', 'Efluente 5'],
            'Fecha': [
                (datetime.now() - timedelta(days=4)).strftime('%Y-%m-%d'),
                (datetime.now() - timedelta(days=3)).strftime('%Y-%m-%d'),
                (datetime.now() - timedelta(days=2)).strftime('%Y-%m-%d'),
                (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                datetime.now().strftime('%Y-%m-%d')
            ],
            'Absorbancia Fosfatos': [-0.0258, -0.0368, -0.0423, -0.0478, -0.0527],
            'Absorbancia Nitratos': [0.0260, 0.0121, -0.0018, -0.0157, -0.0282],
            'Turbidez (NTU)': [8.2, 12.5, 15.8, 18.3, 22.1],
            'pH': [6.8, 6.5, 6.2, 5.9, 5.6],
            'Temperatura (°C)': [22.1, 23.5, 24.8, 25.2, 26.7],
            'Humedad (%)': [65, 72, 68, 75, 80],
            'Caudal (L/s)': [12.5, 11.8, 10.2, 9.5, 8.7],
            'Precipitación (mm)': [0, 5.2, 12.8, 3.5, 8.1]
        }
        
        # Modelos de regresión
        self.fosfatos_model = None
        self.nitratos_model = None
        self.turbidez_model = None

        # Inicializar atributos para evitar errores en los gráficos
        self.quality_scores = []
        self.concentrations = {'Fosfatos': [], 'Nitratos': []}
        
        # Modelos de forecasting
        self.forecast_models = {}
        
        # Modelos de factores ambientales
        self.environmental_models = {}
        
        # Resultados del análisis
        self.results = {}
        
        self.setup_ui()
        self.analyze_data()
        
    def setup_ui(self):
        # Crear pestañas
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Pestaña de datos
        data_frame = ttk.Frame(notebook)
        notebook.add(data_frame, text="Datos")
        self.setup_data_tab(data_frame)
        
        # Pestaña de análisis
        analysis_frame = ttk.Frame(notebook)
        notebook.add(analysis_frame, text="Análisis")
        self.setup_analysis_tab(analysis_frame)
        
        # Pestaña de gráficos
        graphs_frame = ttk.Frame(notebook)
        notebook.add(graphs_frame, text="Gráficos")
        self.setup_graphs_tab(graphs_frame)
        
        # NUEVA PESTAÑA: Pronóstico Temporal
        forecast_frame = ttk.Frame(notebook)
        notebook.add(forecast_frame, text="Pronóstico Temporal")
        self.setup_forecast_tab(forecast_frame)
        
        # NUEVA PESTAÑA: Factores Ambientales
        environmental_frame = ttk.Frame(notebook)
        notebook.add(environmental_frame, text="Factores Ambientales")
        self.setup_environmental_tab(environmental_frame)
        
        # Pestaña de reportes
        reports_frame = ttk.Frame(notebook)
        notebook.add(reports_frame, text="Reportes")
        self.setup_reports_tab(reports_frame)
        
        # Pestaña de métodos numéricos
        methods_frame = ttk.Frame(notebook)
        notebook.add(methods_frame, text="Métodos Numéricos")
        self.setup_methods_tab(methods_frame)
    
    def setup_data_tab(self, parent):
        # Datos de entrada
        input_label = ttk.Label(parent, text="Datos de Entrada (Curva de Calibración)", font=('Arial', 12, 'bold'))
        input_label.grid(row=0, column=0, columnspan=2, pady=10)
        
        input_df = pd.DataFrame(self.input_data)
        input_table = self.create_table(parent, input_df, 1, 0)
        
        # Datos de salida
        output_label = ttk.Label(parent, text="Datos de Salida (Efluentes) con Factores Ambientales", font=('Arial', 12, 'bold'))
        output_label.grid(row=0, column=2, columnspan=2, pady=10)
        
        output_df = pd.DataFrame(self.output_data)
        output_table = self.create_table(parent, output_df, 1, 2)
        
        # Botones de acción
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=2, column=0, columnspan=4, pady=20)
        
        ttk.Button(button_frame, text="Cargar Datos", command=self.load_data).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Actualizar Análisis", command=self.analyze_data).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Exportar Datos", command=self.export_data).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Agregar Muestra", command=self.add_sample).pack(side='left', padx=5)
    
    def setup_analysis_tab(self, parent):
        # Frame para resultados
        results_frame = ttk.LabelFrame(parent, text="Resultados del Análisis")
        results_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Texto para mostrar resultados
        self.results_text = tk.Text(results_frame, height=25, width=100)
        scrollbar = ttk.Scrollbar(results_frame, orient='vertical', command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_graphs_tab(self, parent):
        # Frame para gráficos
        graphs_frame = ttk.Frame(parent)
        graphs_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Notebook para diferentes gráficos
        graph_notebook = ttk.Notebook(graphs_frame)
        graph_notebook.pack(fill='both', expand=True)
        
        # Gráfico de curvas de calibración
        calibration_frame = ttk.Frame(graph_notebook)
        graph_notebook.add(calibration_frame, text="Curvas de Calibración")
        self.calibration_canvas = self.create_calibration_plot(calibration_frame)
        
        # Gráfico de concentraciones estimadas
        concentration_frame = ttk.Frame(graph_notebook)
        graph_notebook.add(concentration_frame, text="Concentraciones Estimadas")
        self.concentration_canvas = self.create_concentration_plot(concentration_frame)
        
        # Gráfico de calidad del agua
        quality_frame = ttk.Frame(graph_notebook)
        graph_notebook.add(quality_frame, text="Calidad del Agua")
        self.quality_canvas = self.create_quality_plot(quality_frame)
        
        # Gráfico de parámetros físicos
        physical_frame = ttk.Frame(graph_notebook)
        graph_notebook.add(physical_frame, text="Parámetros Físicos")
        self.physical_canvas = self.create_physical_plot(physical_frame)
        
        # Gráfico de correlaciones
        correlation_frame = ttk.Frame(graph_notebook)
        graph_notebook.add(correlation_frame, text="Correlaciones")
        self.correlation_canvas = self.create_correlation_plot(correlation_frame)
        
        # Gráfico de evolución temporal
        temporal_frame = ttk.Frame(graph_notebook)
        graph_notebook.add(temporal_frame, text="Evolución Temporal")
        self.temporal_canvas = self.create_temporal_plot(temporal_frame)
    
    def setup_forecast_tab(self, parent):
        # Frame para pronóstico temporal
        forecast_frame = ttk.Frame(parent)
        forecast_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Notebook para diferentes métodos de forecasting
        forecast_notebook = ttk.Notebook(forecast_frame)
        forecast_notebook.pack(fill='both', expand=True)
        
        # ARIMA
        arima_frame = ttk.Frame(forecast_notebook)
        forecast_notebook.add(arima_frame, text="ARIMA")
        self.setup_arima_tab(arima_frame)
        
        # Prophet (simulado)
        prophet_frame = ttk.Frame(forecast_notebook)
        forecast_notebook.add(prophet_frame, text="Prophet")
        self.setup_prophet_tab(prophet_frame)
        
        # LSTM (simulado)
        lstm_frame = ttk.Frame(forecast_notebook)
        forecast_notebook.add(lstm_frame, text="LSTM")
        self.setup_lstm_tab(lstm_frame)
        
        # Comparación de modelos
        compare_frame = ttk.Frame(forecast_notebook)
        forecast_notebook.add(compare_frame, text="Comparación")
        self.setup_forecast_compare_tab(compare_frame)
    
    def setup_arima_tab(self, parent):
        label = ttk.Label(parent, text="Pronóstico ARIMA - Series Temporales", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        # Controles ARIMA
        control_frame = ttk.Frame(parent)
        control_frame.pack(pady=10)
        
        ttk.Label(control_frame, text="Parámetro:").grid(row=0, column=0, padx=5)
        self.arima_param_var = tk.StringVar(value="Fosfatos")
        arima_combo = ttk.Combobox(control_frame, textvariable=self.arima_param_var,
                                  values=["Fosfatos", "Nitratos", "Turbidez", "pH", "Calidad"])
        arima_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(control_frame, text="Orden (p,d,q):").grid(row=0, column=2, padx=5)
        self.arima_p_var = tk.StringVar(value="1")
        ttk.Entry(control_frame, textvariable=self.arima_p_var, width=3).grid(row=0, column=3, padx=2)
        self.arima_d_var = tk.StringVar(value="1")
        ttk.Entry(control_frame, textvariable=self.arima_d_var, width=3).grid(row=0, column=4, padx=2)
        self.arima_q_var = tk.StringVar(value="1")
        ttk.Entry(control_frame, textvariable=self.arima_q_var, width=3).grid(row=0, column=5, padx=2)
        
        ttk.Label(control_frame, text="Días a predecir:").grid(row=0, column=6, padx=5)
        self.arima_days_var = tk.StringVar(value="7")
        ttk.Entry(control_frame, textvariable=self.arima_days_var, width=5).grid(row=0, column=7, padx=5)
        
        ttk.Button(control_frame, text="Ejecutar ARIMA", command=self.run_arima).grid(row=0, column=8, padx=5)
        
        # Frame para resultados ARIMA
        self.arima_result_frame = ttk.Frame(parent)
        self.arima_result_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico ARIMA
        self.arima_canvas = self.create_forecast_plot(self.arima_result_frame, "ARIMA")
        
        # Texto de resultados ARIMA
        self.arima_text = tk.Text(self.arima_result_frame, height=8)
        arima_scrollbar = ttk.Scrollbar(self.arima_result_frame, orient='vertical', command=self.arima_text.yview)
        self.arima_text.configure(yscrollcommand=arima_scrollbar.set)
        self.arima_text.pack(side='bottom', fill='x', padx=5, pady=5)
        arima_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_prophet_tab(self, parent):
        label = ttk.Label(parent, text="Pronóstico Prophet (Simulado)", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        # Controles Prophet
        control_frame = ttk.Frame(parent)
        control_frame.pack(pady=10)
        
        ttk.Label(control_frame, text="Parámetro:").grid(row=0, column=0, padx=5)
        self.prophet_param_var = tk.StringVar(value="Fosfatos")
        prophet_combo = ttk.Combobox(control_frame, textvariable=self.prophet_param_var,
                                    values=["Fosfatos", "Nitratos", "Turbidez", "pH", "Calidad"])
        prophet_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(control_frame, text="Días a predecir:").grid(row=0, column=2, padx=5)
        self.prophet_days_var = tk.StringVar(value="7")
        ttk.Entry(control_frame, textvariable=self.prophet_days_var, width=5).grid(row=0, column=3, padx=5)
        
        ttk.Button(control_frame, text="Ejecutar Prophet", command=self.run_prophet).grid(row=0, column=4, padx=5)
        
        # Frame para resultados Prophet
        self.prophet_result_frame = ttk.Frame(parent)
        self.prophet_result_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico Prophet
        self.prophet_canvas = self.create_forecast_plot(self.prophet_result_frame, "Prophet")
        
        # Texto de resultados Prophet
        self.prophet_text = tk.Text(self.prophet_result_frame, height=8)
        prophet_scrollbar = ttk.Scrollbar(self.prophet_result_frame, orient='vertical', command=self.prophet_text.yview)
        self.prophet_text.configure(yscrollcommand=prophet_scrollbar.set)
        self.prophet_text.pack(side='bottom', fill='x', padx=5, pady=5)
        prophet_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_lstm_tab(self, parent):
        label = ttk.Label(parent, text="Pronóstico LSTM - Red Neuronal (Simulado)", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        # Controles LSTM
        control_frame = ttk.Frame(parent)
        control_frame.pack(pady=10)
        
        ttk.Label(control_frame, text="Parámetro:").grid(row=0, column=0, padx=5)
        self.lstm_param_var = tk.StringVar(value="Fosfatos")
        lstm_combo = ttk.Combobox(control_frame, textvariable=self.lstm_param_var,
                                 values=["Fosfatos", "Nitratos", "Turbidez", "pH", "Calidad"])
        lstm_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(control_frame, text="Días a predecir:").grid(row=0, column=2, padx=5)
        self.lstm_days_var = tk.StringVar(value="7")
        ttk.Entry(control_frame, textvariable=self.lstm_days_var, width=5).grid(row=0, column=3, padx=5)
        
        ttk.Button(control_frame, text="Ejecutar LSTM", command=self.run_lstm).grid(row=0, column=4, padx=5)
        
        # Frame para resultados LSTM
        self.lstm_result_frame = ttk.Frame(parent)
        self.lstm_result_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico LSTM
        self.lstm_canvas = self.create_forecast_plot(self.lstm_result_frame, "LSTM")
        
        # Texto de resultados LSTM
        self.lstm_text = tk.Text(self.lstm_result_frame, height=8)
        lstm_scrollbar = ttk.Scrollbar(self.lstm_result_frame, orient='vertical', command=self.lstm_text.yview)
        self.lstm_text.configure(yscrollcommand=lstm_scrollbar.set)
        self.lstm_text.pack(side='bottom', fill='x', padx=5, pady=5)
        lstm_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_forecast_compare_tab(self, parent):
        label = ttk.Label(parent, text="Comparación de Modelos de Pronóstico", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        # Controles comparación
        control_frame = ttk.Frame(parent)
        control_frame.pack(pady=10)
        
        ttk.Label(control_frame, text="Parámetro:").grid(row=0, column=0, padx=5)
        self.compare_param_var = tk.StringVar(value="Fosfatos")
        compare_combo = ttk.Combobox(control_frame, textvariable=self.compare_param_var,
                                    values=["Fosfatos", "Nitratos", "Turbidez", "pH", "Calidad"])
        compare_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(control_frame, text="Días a predecir:").grid(row=0, column=2, padx=5)
        self.compare_days_var = tk.StringVar(value="7")
        ttk.Entry(control_frame, textvariable=self.compare_days_var, width=5).grid(row=0, column=3, padx=5)
        
        ttk.Button(control_frame, text="Comparar Modelos", command=self.compare_forecast_models).grid(row=0, column=4, padx=5)
        
        # Frame para resultados comparación
        self.compare_result_frame = ttk.Frame(parent)
        self.compare_result_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico comparación
        self.compare_canvas = self.create_forecast_plot(self.compare_result_frame, "Comparación")
        
        # Texto de resultados comparación
        self.compare_text = tk.Text(self.compare_result_frame, height=8)
        compare_scrollbar = ttk.Scrollbar(self.compare_result_frame, orient='vertical', command=self.compare_text.yview)
        self.compare_text.configure(yscrollcommand=compare_scrollbar.set)
        self.compare_text.pack(side='bottom', fill='x', padx=5, pady=5)
        compare_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_environmental_tab(self, parent):
        # Frame para factores ambientales
        environmental_frame = ttk.Frame(parent)
        environmental_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Notebook para diferentes análisis ambientales
        env_notebook = ttk.Notebook(environmental_frame)
        env_notebook.pack(fill='both', expand=True)
        
        # Correlación ambiental
        correlation_frame = ttk.Frame(env_notebook)
        env_notebook.add(correlation_frame, text="Análisis de Correlación")
        self.setup_env_correlation_tab(correlation_frame)
        
        # Modelado multivariable
        modeling_frame = ttk.Frame(env_notebook)
        env_notebook.add(modeling_frame, text="Modelado Multivariable")
        self.setup_env_modeling_tab(modeling_frame)
        
        # Impacto ambiental
        impact_frame = ttk.Frame(env_notebook)
        env_notebook.add(impact_frame, text="Impacto Ambiental")
        self.setup_env_impact_tab(impact_frame)
    
    def setup_env_correlation_tab(self, parent):
        label = ttk.Label(parent, text="Análisis de Correlación con Factores Ambientales", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        ttk.Button(parent, text="Calcular Correlaciones", command=self.calculate_environmental_correlations).pack(pady=10)
        
        # Frame para resultados de correlación
        self.env_corr_frame = ttk.Frame(parent)
        self.env_corr_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico de correlación ambiental
        self.env_corr_canvas = self.create_env_correlation_plot(self.env_corr_frame)
        
        # Texto de resultados de correlación
        self.env_corr_text = tk.Text(self.env_corr_frame, height=10)
        env_corr_scrollbar = ttk.Scrollbar(self.env_corr_frame, orient='vertical', command=self.env_corr_text.yview)
        self.env_corr_text.configure(yscrollcommand=env_corr_scrollbar.set)
        self.env_corr_text.pack(side='bottom', fill='x', padx=5, pady=5)
        env_corr_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_env_modeling_tab(self, parent):
        label = ttk.Label(parent, text="Modelado Predictivo Multivariable", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        # Controles modelado
        control_frame = ttk.Frame(parent)
        control_frame.pack(pady=10)
        
        ttk.Label(control_frame, text="Variable objetivo:").grid(row=0, column=0, padx=5)
        self.target_var = tk.StringVar(value="Fosfatos")
        target_combo = ttk.Combobox(control_frame, textvariable=self.target_var,
                                   values=["Fosfatos", "Nitratos", "Turbidez", "pH", "Calidad"])
        target_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(control_frame, text="Modelo:").grid(row=0, column=2, padx=5)
        self.model_type_var = tk.StringVar(value="Random Forest")
        model_combo = ttk.Combobox(control_frame, textvariable=self.model_type_var,
                                  values=["Random Forest", "Regresión Lineal", "Red Neuronal"])
        model_combo.grid(row=0, column=3, padx=5)
        
        ttk.Button(control_frame, text="Entrenar Modelo", command=self.train_environmental_model).grid(row=0, column=4, padx=5)
        
        # Frame para resultados de modelado
        self.env_model_frame = ttk.Frame(parent)
        self.env_model_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico de importancia de características
        self.env_model_canvas = self.create_env_model_plot(self.env_model_frame)
        
        # Texto de resultados de modelado
        self.env_model_text = tk.Text(self.env_model_frame, height=10)
        env_model_scrollbar = ttk.Scrollbar(self.env_model_frame, orient='vertical', command=self.env_model_text.yview)
        self.env_model_text.configure(yscrollcommand=env_model_scrollbar.set)
        self.env_model_text.pack(side='bottom', fill='x', padx=5, pady=5)
        env_model_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_env_impact_tab(self, parent):
        label = ttk.Label(parent, text="Análisis de Impacto Ambiental", font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        ttk.Button(parent, text="Analizar Impacto", command=self.analyze_environmental_impact).pack(pady=10)
        
        # Frame para resultados de impacto
        self.env_impact_frame = ttk.Frame(parent)
        self.env_impact_frame.pack(fill='both', expand=True, pady=10)
        
        # Gráfico de impacto ambiental
        self.env_impact_canvas = self.create_env_impact_plot(self.env_impact_frame)
        
        # Texto de resultados de impacto
        self.env_impact_text = tk.Text(self.env_impact_frame, height=15)
        env_impact_scrollbar = ttk.Scrollbar(self.env_impact_frame, orient='vertical', command=self.env_impact_text.yview)
        self.env_impact_text.configure(yscrollcommand=env_impact_scrollbar.set)
        self.env_impact_text.pack(side='bottom', fill='both', expand=True, padx=5, pady=5)
        env_impact_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_reports_tab(self, parent):
        # Frame para reportes
        reports_frame = ttk.Frame(parent)
        reports_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Botones de acción
        ttk.Button(reports_frame, text="Generar Reporte PDF", command=self.generate_pdf_report).pack(pady=5)
        ttk.Button(reports_frame, text="Generar Reporte de Calidad", command=self.generate_quality_report).pack(pady=5)
        ttk.Button(reports_frame, text="Generar Reporte Técnico", command=self.generate_technical_report).pack(pady=5)
        ttk.Button(reports_frame, text="Generar Reporte de Pronóstico", command=self.generate_forecast_report).pack(pady=5)
        
        # Área de texto para mostrar reportes
        self.report_text = tk.Text(reports_frame, height=25, width=100)
        scrollbar = ttk.Scrollbar(reports_frame, orient='vertical', command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=scrollbar.set)
        
        self.report_text.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_methods_tab(self, parent):
        # Frame para métodos numéricos
        methods_frame = ttk.Frame(parent)
        methods_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        methods_notebook = ttk.Notebook(methods_frame)
        methods_notebook.pack(fill='both', expand=True)
        
        # Pestañas para cada método numérico
        interpolation_frame = ttk.Frame(methods_notebook)
        methods_notebook.add(interpolation_frame, text="Interpolación")
        self.setup_interpolation_tab(interpolation_frame)
        
        derivation_frame = ttk.Frame(methods_notebook)
        methods_notebook.add(derivation_frame, text="Derivación")
        self.setup_derivation_tab(derivation_frame)
        
        integration_frame = ttk.Frame(methods_notebook)
        methods_notebook.add(integration_frame, text="Integración")
        self.setup_integration_tab(integration_frame)
    
    def setup_interpolation_tab(self, parent):
        # Interpolación
        label = ttk.Label(parent, text="Métodos de Interpolación para Datos de Calidad del Agua", 
                         font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        control_frame = ttk.Frame(parent)
        control_frame.pack(pady=10)
        
        ttk.Label(control_frame, text="Seleccionar parámetro:").grid(row=0, column=0, padx=5)
        self.interp_var = tk.StringVar(value="Fosfatos")
        interp_combo = ttk.Combobox(control_frame, textvariable=self.interp_var,
                                   values=["Fosfatos", "Nitratos", "Turbidez", "pH"])
        interp_combo.grid(row=0, column=1, padx=5)
        
        ttk.Label(control_frame, text="Método:").grid(row=0, column=2, padx=5)
        self.method_var = tk.StringVar(value="Lineal")
        method_combo = ttk.Combobox(control_frame, textvariable=self.method_var,
                                   values=["Lineal", "Polinomial (2° grado)", "Polinomial (3° grado)"])
        method_combo.grid(row=0, column=3, padx=5)
        
        ttk.Button(control_frame, text="Calcular Interpolación", 
                  command=self.calculate_interpolation).grid(row=0, column=4, padx=5)
        
        self.interp_result_frame = ttk.Frame(parent)
        self.interp_result_frame.pack(fill='both', expand=True, pady=10)
        
        self.interp_canvas = self.create_interpolation_plot(self.interp_result_frame)
    
    def setup_derivation_tab(self, parent):
        # Derivación
        label = ttk.Label(parent, text="Derivación Numérica - Tasa de Cambio de Parámetros", 
                         font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        ttk.Button(parent, text="Calcular Derivadas", command=self.calculate_derivatives).pack(pady=10)
        
        deriv_frame = ttk.Frame(parent)
        deriv_frame.pack(fill='both', expand=True, pady=10)
        
        self.deriv_text = tk.Text(deriv_frame, height=15, width=80)
        deriv_scrollbar = ttk.Scrollbar(deriv_frame, orient='vertical', command=self.deriv_text.yview)
        self.deriv_text.configure(yscrollcommand=deriv_scrollbar.set)
        
        self.deriv_text.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        deriv_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def setup_integration_tab(self, parent):
        # Integración
        label = ttk.Label(parent, text="Integración Numérica - Acumulación de Contaminantes", 
                         font=('Arial', 12, 'bold'))
        label.pack(pady=10)
        
        ttk.Button(parent, text="Calcular Integrales", command=self.calculate_integrals).pack(pady=10)
        
        integ_frame = ttk.Frame(parent)
        integ_frame.pack(fill='both', expand=True, pady=10)
        
        self.integ_text = tk.Text(integ_frame, height=15, width=80)
        integ_scrollbar = ttk.Scrollbar(integ_frame, orient='vertical', command=self.integ_text.yview)
        self.integ_text.configure(yscrollcommand=integ_scrollbar.set)
        
        self.integ_text.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        integ_scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
    def create_table(self, parent, dataframe, row, column):
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=column, columnspan=2, padx=10, pady=10)
        
        # Crear Treeview
        tree = ttk.Treeview(frame)
        tree["columns"] = list(dataframe.columns)
        tree["show"] = "headings"
        
        # Configurar columnas
        for col in dataframe.columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        # Añadir datos
        for i, row_data in dataframe.iterrows():
            tree.insert("", "end", values=list(row_data))
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        return tree

    def create_calibration_plot(self, parent):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        
        # Gráfico de fosfatos
        x_fosfatos = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_fosfatos = self.input_data['Absorbancia Fosfatos']
        
        ax1.scatter(x_fosfatos, y_fosfatos, color='blue', label='Datos', s=50)
        
        if self.fosfatos_model:
            x_range = np.linspace(0, 5, 100).reshape(-1, 1)
            y_pred = self.fosfatos_model.predict(x_range)
            ax1.plot(x_range, y_pred, color='red', label='Regresión', linewidth=2)
        
        ax1.set_xlabel('Concentración (mg/L)')
        ax1.set_ylabel('Absorbancia')
        ax1.set_title('Curva de Calibración - Fosfatos')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfico de nitratos
        x_nitratos = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_nitratos = self.input_data['Absorbancia Nitratos']
        
        ax2.scatter(x_nitratos, y_nitratos, color='green', label='Datos', s=50)
        
        if self.nitratos_model:
            x_range = np.linspace(0, 5, 100).reshape(-1, 1)
            y_pred = self.nitratos_model.predict(x_range)
            ax2.plot(x_range, y_pred, color='red', label='Regresión', linewidth=2)
        
        ax2.set_xlabel('Concentración (mg/L)')
        ax2.set_ylabel('Absorbancia')
        ax2.set_title('Curva de Calibración - Nitratos')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Gráfico de turbidez
        x_turbidez = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_turbidez = self.input_data['Turbidez (NTU)']
        
        ax3.scatter(x_turbidez, y_turbidez, color='orange', label='Datos', s=50)
        
        if hasattr(self, 'turbidez_model') and self.turbidez_model:
            x_range = np.linspace(0, 5, 100).reshape(-1, 1)
            y_pred = self.turbidez_model.predict(x_range)
            ax3.plot(x_range, y_pred, color='red', label='Regresión', linewidth=2)
        
        ax3.set_xlabel('Concentración (mg/L)')
        ax3.set_ylabel('Turbidez (NTU)')
        ax3.set_title('Relación Concentración-Turbidez')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Gráfico de pH
        x_ph = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_ph = self.input_data['pH']
        
        ax4.scatter(x_ph, y_ph, color='purple', label='Datos', s=50)
        ax4.set_xlabel('Concentración (mg/L)')
        ax4.set_ylabel('pH')
        ax4.set_title('Relación Concentración-pH')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_concentration_plot(self, parent):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        muestras = self.output_data['Muestra']
        conc_fosfatos = self.concentrations['Fosfatos']
        conc_nitratos = self.concentrations['Nitratos']

        # Verifica que los datos tengan la misma longitud y no estén vacíos
        if (
            len(muestras) > 0 and
            len(conc_fosfatos) == len(muestras) and
            len(conc_nitratos) == len(muestras)
        ):
            # Gráfico de concentraciones de fosfatos
            bars1 = ax1.bar(muestras, conc_fosfatos, color='lightblue', alpha=0.7, edgecolor='navy')
            ax1.set_xlabel('Muestras')
            ax1.set_ylabel('Concentración (mg/L)')
            ax1.set_title('Concentración de Fosfatos en Efluentes')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)
            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom', fontsize=8)

            # Gráfico de concentraciones de nitratos
            bars2 = ax2.bar(muestras, conc_nitratos, color='lightgreen', alpha=0.7, edgecolor='darkgreen')
            ax2.set_xlabel('Muestras')
            ax2.set_ylabel('Concentración (mg/L)')
            ax2.set_title('Concentración de Nitratos en Efluentes')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3)
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom', fontsize=8)

            # Gráfico de turbidez
            turbidez = self.output_data['Turbidez (NTU)']
            bars3 = ax3.bar(muestras, turbidez, color='lightcoral', alpha=0.7, edgecolor='darkred')
            ax3.set_xlabel('Muestras')
            ax3.set_ylabel('Turbidez (NTU)')
            ax3.set_title('Turbidez en Efluentes')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3)
            for bar in bars3:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=8)

            # Gráfico de pH
            ph = self.output_data['pH']
            bars4 = ax4.bar(muestras, ph, color='plum', alpha=0.7, edgecolor='purple')
            ax4.set_xlabel('Muestras')
            ax4.set_ylabel('pH')
            ax4.set_title('pH en Efluentes')
            ax4.tick_params(axis='x', rotation=45)
            ax4.grid(True, alpha=0.3)
            for bar in bars4:
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}', ha='center', va='bottom', fontsize=8)
        else:
            # Si los datos no están listos, muestra mensaje en los subgráficos
            for ax in [ax1, ax2, ax3, ax4]:
                ax.text(0.5, 0.5, "Sin datos", ha='center', va='center', fontsize=16, color='gray')
                ax.set_xticks([])
                ax.set_yticks([])

        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        return canvas
    
    def create_quality_plot(self, parent):
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if hasattr(self, 'quality_scores') and len(self.quality_scores) > 0:
            muestras = self.output_data['Muestra']
            scores = self.quality_scores
            
            colors = ['green' if score >= 70 else 'orange' if score >= 50 else 'red' for score in scores]
            
            bars = ax.bar(muestras, scores, color=colors, alpha=0.7, edgecolor='black')
            ax.set_xlabel('Muestras')
            ax.set_ylabel('Puntuación de Calidad')
            ax.set_title('Calidad del Agua en Efluentes')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 100)
            
            ax.axhline(y=70, color='green', linestyle='--', alpha=0.7, label='Buena Calidad (>70)')
            ax.axhline(y=50, color='orange', linestyle='--', alpha=0.7, label='Calidad Moderada (50-70)')
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Mala Calidad (<50)')
            ax.legend()
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_physical_plot(self, parent):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        if hasattr(self, 'concentrations') and len(self.concentrations['Fosfatos']) > 0:
            muestras = self.output_data['Muestra']
            
            params = ['Fosfatos', 'Nitratos', 'Turbidez', 'pH']
            normalized_data = []
            
            for i in range(len(muestras)):
                f_norm = min(self.concentrations['Fosfatos'][i] / 0.5, 1)
                n_norm = min(self.concentrations['Nitratos'][i] / 50, 1)
                t_norm = min(self.output_data['Turbidez (NTU)'][i] / 25, 1)
                p_norm = min(abs(self.output_data['pH'][i] - 7) / 3, 1)
                
                normalized_data.append([f_norm, n_norm, t_norm, p_norm])
            
            angles = np.linspace(0, 2*np.pi, len(params), endpoint=False).tolist()
            angles += angles[:1]
            
            ax1 = fig.add_subplot(121, polar=True)
            for i, muestra in enumerate(muestras):
                values = normalized_data[i]
                values += values[:1]
                ax1.plot(angles, values, 'o-', linewidth=2, label=muestra)
                ax1.fill(angles, values, alpha=0.1)
            
            ax1.set_xticks(angles[:-1])
            ax1.set_xticklabels(params)
            ax1.set_ylim(0, 1)
            ax1.set_title('Perfil de Contaminantes (Normalizado)')
            ax1.legend(bbox_to_anchor=(1.1, 1.1))
        
        if hasattr(self, 'quality_scores') and len(self.quality_scores) > 0:
            ax2.scatter(self.output_data['pH'], self.output_data['Turbidez (NTU)'], 
                       c=self.quality_scores, cmap='RdYlGn', s=100, alpha=0.7)
            ax2.set_xlabel('pH')
            ax2.set_ylabel('Turbidez (NTU)')
            ax2.set_title('Relación pH vs Turbidez')
            ax2.grid(True, alpha=0.3)
            
            cbar = plt.colorbar(ax2.collections[0], ax=ax2)
            cbar.set_label('Puntuación de Calidad')
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_correlation_plot(self, parent):
        fig, ax = plt.subplots(figsize=(10, 8))
        
        data_dict = {
            'Fosfatos': self.concentrations['Fosfatos'] if hasattr(self, 'concentrations') and len(self.concentrations['Fosfatos']) > 0 else [0]*5,
            'Nitratos': self.concentrations['Nitratos'] if hasattr(self, 'concentrations') and len(self.concentrations['Nitratos']) > 0 else [0]*5,
            'Turbidez': self.output_data['Turbidez (NTU)'],
            'pH': self.output_data['pH'],
            'Calidad': self.quality_scores if hasattr(self, 'quality_scores') and len(self.quality_scores) > 0 else [0]*5
        }
        
        df = pd.DataFrame(data_dict)
        corr_matrix = df.corr()
        
        im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        
        for i in range(len(corr_matrix)):
            for j in range(len(corr_matrix)):
                text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                              ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_xticks(range(len(corr_matrix)))
        ax.set_yticks(range(len(corr_matrix)))
        ax.set_xticklabels(corr_matrix.columns, rotation=45)
        ax.set_yticklabels(corr_matrix.columns)
        ax.set_title('Matriz de Correlación entre Parámetros')
        
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel('Coeficiente de Correlación', rotation=-90, va="bottom")
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_temporal_plot(self, parent):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        if hasattr(self, 'concentrations') and len(self.concentrations['Fosfatos']) > 0:
            muestras = self.output_data['Muestra']
            x_pos = range(len(muestras))
            
            ax1.plot(x_pos, self.concentrations['Fosfatos'], 'o-', color='blue', 
                    label='Fosfatos', linewidth=2, markersize=8)
            ax1.plot(x_pos, self.concentrations['Nitratos'], 's-', color='green', 
                    label='Nitratos', linewidth=2, markersize=8)
            ax1.plot(x_pos, self.output_data['Turbidez (NTU)'], '^-', color='red', 
                    label='Turbidez', linewidth=2, markersize=8)
            
            ax1.set_xlabel('Muestras (Orden Temporal)')
            ax1.set_ylabel('Valores')
            ax1.set_title('Evolución Temporal de Parámetros de Calidad')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(muestras, rotation=45)
            
            ax2_twin = ax1.twinx()
            ax2_twin.plot(x_pos, self.output_data['pH'], 'd-', color='purple', 
                         label='pH', linewidth=2, markersize=8)
            ax2_twin.set_ylabel('pH')
            ax2_twin.legend(loc='upper right')
            
            ax2.plot(x_pos, self.quality_scores, 'o-', color='orange', 
                    linewidth=3, markersize=10, label='Puntuación de Calidad')
            ax2.fill_between(x_pos, 0, self.quality_scores, alpha=0.3, color='orange')
            
            ax2.axhline(y=70, color='green', linestyle='--', alpha=0.7, label='Límite Buena Calidad')
            ax2.axhline(y=50, color='red', linestyle='--', alpha=0.7, label='Límite Mala Calidad')
            
            ax2.set_xlabel('Muestras (Orden Temporal)')
            ax2.set_ylabel('Puntuación de Calidad')
            ax2.set_title('Evolución de la Calidad del Agua')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(muestras, rotation=45)
            ax2.set_ylim(0, 100)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_interpolation_plot(self, parent):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title('Interpolación de Datos - Seleccione Parámetro y Método')
        ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_forecast_plot(self, parent, title):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title(f'Pronóstico {title} - Seleccione Parámetro y Ejecute Modelo')
        ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_env_correlation_plot(self, parent):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title('Correlación Ambiental - Ejecute Análisis')
        ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_env_model_plot(self, parent):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title('Modelado Ambiental - Entrene Modelo')
        ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_env_impact_plot(self, parent):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title('Impacto Ambiental - Ejecute Análisis')
        ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas

    def analyze_data(self):
        # Realizar regresión lineal para fosfatos
        x_fosfatos = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_fosfatos = self.input_data['Absorbancia Fosfatos']
        
        self.fosfatos_model = LinearRegression()
        self.fosfatos_model.fit(x_fosfatos, y_fosfatos)
        
        # Realizar regresión lineal para nitratos
        x_nitratos = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_nitratos = self.input_data['Absorbancia Nitratos']
        
        self.nitratos_model = LinearRegression()
        self.nitratos_model.fit(x_nitratos, y_nitratos)
        
        if 'Turbidez (NTU)' in self.input_data and len(self.input_data['Turbidez (NTU)']) > 0:
            x_turbidez = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
            y_turbidez = self.input_data['Turbidez (NTU)']
            
            self.turbidez_model = LinearRegression()
            self.turbidez_model.fit(x_turbidez, y_turbidez)
        
        absorbancia_fosfatos = np.array(self.output_data['Absorbancia Fosfatos']).reshape(-1, 1)
        absorbancia_nitratos = np.array(self.output_data['Absorbancia Nitratos']).reshape(-1, 1)
        
        conc_fosfatos = np.maximum(0, self.fosfatos_model.predict(absorbancia_fosfatos))
        conc_nitratos = np.maximum(0, self.nitratos_model.predict(absorbancia_nitratos))
        
        self.concentrations = {
            'Fosfatos': conc_fosfatos.flatten(),
            'Nitratos': conc_nitratos.flatten()
        }
        
        self.quality_scores = self.evaluate_water_quality(
            conc_fosfatos.flatten(), 
            conc_nitratos.flatten(),
            self.output_data['Turbidez (NTU)'],
            self.output_data['pH']
        )
        
        self.display_results()
        self.update_graphs()
    
    def evaluate_water_quality(self, fosfatos, nitratos, turbidez, ph):
        scores = []
        
        for f, n, t, p in zip(fosfatos, nitratos, turbidez, ph):
            if f <= 0.1:
                f_score = 30
            elif f <= 0.5:
                f_score = 30 - (f - 0.1) / 0.4 * 15
            else:
                f_score = max(0, 15 - (f - 0.5) * 10)
            
            if n <= 10:
                n_score = 30
            elif n <= 50:
                n_score = 30 - (n - 10) / 40 * 15
            else:
                n_score = max(0, 15 - (n - 50) * 0.2)
            
            if t <= 5:
                t_score = 20
            elif t <= 15:
                t_score = 20 - (t - 5) / 10 * 10
            else:
                t_score = max(0, 10 - (t - 15) * 0.5)
            
            if 6.5 <= p <= 8.5:
                p_score = 20
            elif 6.0 <= p < 6.5 or 8.5 < p <= 9.0:
                p_score = 15 - abs(p - 7.25) * 5
            else:
                p_score = max(0, 10 - abs(p - 7.25) * 2)
            
            total_score = f_score + n_score + t_score + p_score
            scores.append(total_score)
        
        return scores
    
    def display_results(self):
        self.results_text.delete(1.0, tk.END)
        
        # Información de modelos
        self.results_text.insert(tk.END, "MODELOS DE REGRESIÓN\n")
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        self.results_text.insert(tk.END, "FOSFATOS:\n")
        self.results_text.insert(tk.END, f"Ecuación: y = {self.fosfatos_model.coef_[0]:.4f}x + {self.fosfatos_model.intercept_:.4f}\n")
        self.results_text.insert(tk.END, f"R²: {self.fosfatos_model.score(np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1), self.input_data['Absorbancia Fosfatos']):.4f}\n\n")
        
        self.results_text.insert(tk.END, "NITRATOS:\n")
        self.results_text.insert(tk.END, f"Ecuación: y = {self.nitratos_model.coef_[0]:.4f}x + {self.nitratos_model.intercept_:.4f}\n")
        self.results_text.insert(tk.END, f"R²: {self.nitratos_model.score(np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1), self.input_data['Absorbancia Nitratos']):.4f}\n\n")
        
        # Concentraciones estimadas
        self.results_text.insert(tk.END, "CONCENTRACIONES ESTIMADAS EN EFLUENTES\n")
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        for i, muestra in enumerate(self.output_data['Muestra']):
            self.results_text.insert(tk.END, f"{muestra}:\n")
            self.results_text.insert(tk.END, f"  Fosfatos: {self.concentrations['Fosfatos'][i]:.4f} mg/L\n")
            self.results_text.insert(tk.END, f"  Nitratos: {self.concentrations['Nitratos'][i]:.4f} mg/L\n")
            self.results_text.insert(tk.END, f"  Turbidez: {self.output_data['Turbidez (NTU)'][i]:.2f} NTU\n")
            self.results_text.insert(tk.END, f"  pH: {self.output_data['pH'][i]:.2f}\n")
            self.results_text.insert(tk.END, f"  Puntuación de calidad: {self.quality_scores[i]:.1f}/100\n")
            
            # Evaluación cualitativa
            if self.quality_scores[i] >= 70:
                evaluacion = "BUENA CALIDAD"
            elif self.quality_scores[i] >= 50:
                evaluacion = "CALIDAD MODERADA"
            else:
                evaluacion = "MALA CALIDAD"
            
            self.results_text.insert(tk.END, f"  Evaluación: {evaluacion}\n\n")
        
        # Resumen estadístico
        self.results_text.insert(tk.END, "RESUMEN ESTADÍSTICO\n")
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        self.results_text.insert(tk.END, "Fosfatos:\n")
        self.results_text.insert(tk.END, f"  Mínimo: {np.min(self.concentrations['Fosfatos']):.4f} mg/L\n")
        self.results_text.insert(tk.END, f"  Máximo: {np.max(self.concentrations['Fosfatos']):.4f} mg/L\n")
        self.results_text.insert(tk.END, f"  Promedio: {np.mean(self.concentrations['Fosfatos']):.4f} mg/L\n")
        self.results_text.insert(tk.END, f"  Desviación estándar: {np.std(self.concentrations['Fosfatos']):.4f} mg/L\n\n")
        
        self.results_text.insert(tk.END, "Nitratos:\n")
        self.results_text.insert(tk.END, f"  Mínimo: {np.min(self.concentrations['Nitratos']):.4f} mg/L\n")
        self.results_text.insert(tk.END, f"  Máximo: {np.max(self.concentrations['Nitratos']):.4f} mg/L\n")
        self.results_text.insert(tk.END, f"  Promedio: {np.mean(self.concentrations['Nitratos']):.4f} mg/L\n")
        self.results_text.insert(tk.END, f"  Desviación estándar: {np.std(self.concentrations['Nitratos']):.4f} mg/L\n\n")
        
        self.results_text.insert(tk.END, "Calidad del agua:\n")
        self.results_text.insert(tk.END, f"  Puntuación promedio: {np.mean(self.quality_scores):.1f}/100\n")
        self.results_text.insert(tk.END, f"  Mínimo: {np.min(self.quality_scores):.1f}/100\n")
        self.results_text.insert(tk.END, f"  Máximo: {np.max(self.quality_scores):.1f}/100\n")
        
        promedio = np.mean(self.quality_scores)
        if promedio >= 70:
            evaluacion_general = "BUENA CALIDAD"
        elif promedio >= 50:
            evaluacion_general = "CALIDAD MODERADA - Se recomienda monitoreo continuo"
        else:
            evaluacion_general = "MALA CALIDAD - Se requieren medidas correctivas"
        
        self.results_text.insert(tk.END, f"\nEVALUACIÓN GENERAL: {evaluacion_general}\n")
    
    def update_graphs(self):
        # Destruir y recrear canvases de manera segura
        try:
            if hasattr(self, 'calibration_canvas'):
                self.calibration_canvas.get_tk_widget().destroy()
            if hasattr(self, 'concentration_canvas'):
                self.concentration_canvas.get_tk_widget().destroy()
            if hasattr(self, 'quality_canvas'):
                self.quality_canvas.get_tk_widget().destroy()
            if hasattr(self, 'physical_canvas'):
                self.physical_canvas.get_tk_widget().destroy()
            if hasattr(self, 'correlation_canvas'):
                self.correlation_canvas.get_tk_widget().destroy()
            if hasattr(self, 'temporal_canvas'):
                self.temporal_canvas.get_tk_widget().destroy()
        except Exception:
            pass
        
        # Recrear gráficos en los mismos frames
        notebooks = [w for w in self.root.winfo_children() if isinstance(w, ttk.Notebook)]
        if notebooks:
            nb = notebooks[0]
            for i in range(nb.index("end")):
                try:
                    tab_text = nb.tab(i, option="text")
                    frame = nb.nametowidget(nb.tabs()[i])
                    if tab_text == "Curvas de Calibración":
                        self.calibration_canvas = self.create_calibration_plot(frame)
                    elif tab_text == "Concentraciones Estimadas":
                        self.concentration_canvas = self.create_concentration_plot(frame)
                    elif tab_text == "Calidad del Agua":
                        self.quality_canvas = self.create_quality_plot(frame)
                    elif tab_text == "Parámetros Físicos":
                        self.physical_canvas = self.create_physical_plot(frame)
                    elif tab_text == "Correlaciones":
                        self.correlation_canvas = self.create_correlation_plot(frame)
                    elif tab_text == "Evolución Temporal":
                        self.temporal_canvas = self.create_temporal_plot(frame)
                except Exception:
                    pass

    def load_data(self):
        # Función para cargar datos desde archivo
        file_path = filedialog.askopenfilename(
            title="Seleccionar archivo de datos",
            filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                if file_path.endswith('.xlsx'):
                    df = pd.read_excel(file_path)
                else:
                    df = pd.read_csv(file_path)
                
                messagebox.showinfo("Éxito", "Datos cargados correctamente (implementación básica)")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo cargar el archivo: {str(e)}")

    def export_data(self):
        # Función para exportar datos
        file_path = filedialog.asksaveasfilename(
            title="Guardar datos exportados",
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv")]
        )
        
        if file_path:
            try:
                resultados_df = pd.DataFrame({
                    'Muestra': self.output_data['Muestra'],
                    'Absorbancia Fosfatos': self.output_data['Absorbancia Fosfatos'],
                    'Absorbancia Nitratos': self.output_data['Absorbancia Nitratos'],
                    'Concentración Fosfatos (mg/L)': self.concentrations['Fosfatos'],
                    'Concentración Nitratos (mg/L)': self.concentrations['Nitratos'],
                    'Turbidez (NTU)': self.output_data['Turbidez (NTU)'],
                    'pH': self.output_data['pH'],
                    'Puntuación Calidad': self.quality_scores,
                    'Evaluación': ['BUENA' if score >= 70 else 'MODERADA' if score >= 50 else 'MALA' for score in self.quality_scores]
                })
                
                if file_path.endswith('.xlsx'):
                    resultados_df.to_excel(file_path, index=False)
                else:
                    resultados_df.to_csv(file_path, index=False)
                
                messagebox.showinfo("Éxito", "Datos exportados correctamente")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo exportar el archivo: {str(e)}")

    def add_sample(self):
        # Función para añadir muestras manualmente
        add_window = tk.Toplevel(self.root)
        add_window.title("Agregar Nueva Muestra")
        add_window.geometry("400x300")
        
        ttk.Label(add_window, text="Datos de la Nueva Muestra", font=('Arial', 12, 'bold')).pack(pady=10)
        
        fields_frame = ttk.Frame(add_window)
        fields_frame.pack(pady=10)
        
        entries = {}
        fields = ['Absorbancia Fosfatos', 'Absorbancia Nitratos', 'Turbidez (NTU)', 'pH']
        
        for i, field in enumerate(fields):
            ttk.Label(fields_frame, text=field + ":").grid(row=i, column=0, padx=5, pady=5, sticky='e')
            entries[field] = ttk.Entry(fields_frame)
            entries[field].grid(row=i, column=1, padx=5, pady=5)
        
        def save_sample():
            try:
                new_sample = {
                    'Muestra': f'Efluente {len(self.output_data["Muestra"]) + 1}',
                    'Absorbancia Fosfatos': float(entries['Absorbancia Fosfatos'].get()),
                    'Absorbancia Nitratos': float(entries['Absorbancia Nitratos'].get()),
                    'Turbidez (NTU)': float(entries['Turbidez (NTU)'].get()),
                    'pH': float(entries['pH'].get())
                }
                
                for key, value in new_sample.items():
                    self.output_data[key].append(value)
                
                self.analyze_data()
                add_window.destroy()
                messagebox.showinfo("Éxito", "Muestra agregada correctamente")
                
            except ValueError:
                messagebox.showerror("Error", "Por favor ingrese valores numéricos válidos")
        
        ttk.Button(add_window, text="Guardar Muestra", command=save_sample).pack(pady=10)

    def calculate_interpolation(self):
        # Implementar interpolación numérica
        parameter = self.interp_var.get()
        method = self.method_var.get()
        
        # Obtener datos según el parámetro seleccionado
        if parameter == "Fosfatos":
            x = np.array(self.input_data['Concentración (mg/L)'])
            y = self.input_data['Absorbancia Fosfatos']
            y_label = "Absorbancia Fosfatos"
        elif parameter == "Nitratos":
            x = np.array(self.input_data['Concentración (mg/L)'])
            y = self.input_data['Absorbancia Nitratos']
            y_label = "Absorbancia Nitratos"
        elif parameter == "Turbidez":
            x = np.array(self.input_data['Concentración (mg/L)'])
            y = self.input_data['Turbidez (NTU)']
            y_label = "Turbidez (NTU)"
        else:  # pH
            x = np.array(self.input_data['Concentración (mg/L)'])
            y = self.input_data['pH']
            y_label = "pH"
        
        # Crear puntos para interpolación
        x_range = np.linspace(min(x), max(x), 100)
        
        # Aplicar método de interpolación seleccionado
        if method == "Lineal":
            y_interp = np.interp(x_range, x, y)
        elif method == "Polinomial (2° grado)":
            coef = np.polyfit(x, y, 2)
            poly = np.poly1d(coef)
            y_interp = poly(x_range)
        else:  # Polinomial (3° grado)
            coef = np.polyfit(x, y, 3)
            poly = np.poly1d(coef)
            y_interp = poly(x_range)
        
        # Actualizar gráfico de interpolación
        self.update_interpolation_plot(x, y, x_range, y_interp, parameter, y_label, method)
    
    def update_interpolation_plot(self, x_orig, y_orig, x_interp, y_interp, parameter, y_label, method):
        # Limpiar el frame anterior
        for widget in self.interp_result_frame.winfo_children():
            widget.destroy()
        
        # Crear nuevo gráfico
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Graficar datos originales
        ax.scatter(x_orig, y_orig, color='red', s=50, label='Datos Originales', zorder=5)
        
        # Graficar interpolación
        ax.plot(x_interp, y_interp, 'b-', label=f'Interpolación {method}', linewidth=2)
        
        ax.set_xlabel('Concentración (mg/L)')
        ax.set_ylabel(y_label)
        ax.set_title(f'Interpolación {method} - {parameter}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, self.interp_result_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Añadir información numérica
        info_text = f"Interpolación {method} aplicada a {parameter}\n"
        info_text += f"Rango de concentración: {min(x_orig):.1f} - {max(x_orig):.1f} mg/L\n"
        info_text += f"Valores interpolados calculados para 100 puntos\n"
        
        # Calcular error si es polinomial
        if "Polinomial" in method:
            if "2°" in method:
                coef = np.polyfit(x_orig, y_orig, 2)
                poly = np.poly1d(coef)
                y_pred = poly(x_orig)
            else:
                coef = np.polyfit(x_orig, y_orig, 3)
                poly = np.poly1d(coef)
                y_pred = poly(x_orig)
            
            mse = mean_squared_error(y_orig, y_pred)
            r2 = r2_score(y_orig, y_pred)
            info_text += f"Error cuadrático medio: {mse:.6f}\n"
            info_text += f"Coeficiente R²: {r2:.4f}\n"
        
        info_label = ttk.Label(self.interp_result_frame, text=info_text, font=('Arial', 10))
        info_label.pack(pady=10)

    def calculate_derivatives(self):
        # Implementar derivación numérica
        self.deriv_text.delete(1.0, tk.END)
        
        self.deriv_text.insert(tk.END, "ANÁLISIS DE DERIVADAS NUMÉRICAS\n")
        self.deriv_text.insert(tk.END, "="*50 + "\n\n")
        
        # Calcular derivadas para diferentes parámetros
        parameters = {
            'Fosfatos': self.concentrations['Fosfatos'] if hasattr(self, 'concentrations') else [0]*5,
            'Nitratos': self.concentrations['Nitratos'] if hasattr(self, 'concentrations') else [0]*5,
            'Turbidez': self.output_data['Turbidez (NTU)'],
            'pH': self.output_data['pH'],
            'Calidad': self.quality_scores if hasattr(self, 'quality_scores') else [0]*5
        }
        
        muestras = self.output_data['Muestra']
        
        for param_name, values in parameters.items():
            self.deriv_text.insert(tk.END, f"\n{param_name.upper()}:\n")
            self.deriv_text.insert(tk.END, "-"*30 + "\n")
            
            # Calcular derivadas usando diferencias finitas
            derivatives = []
            for i in range(len(values)-1):
                deriv = values[i+1] - values[i]  # Derivada forward simple
                derivatives.append(deriv)
                
                trend = "↑ AUMENTANDO" if deriv > 0 else "↓ DISMINUYENDO" if deriv < 0 else "→ ESTABLE"
                self.deriv_text.insert(tk.END, f"  {muestras[i]} → {muestras[i+1]}: {deriv:.4f} ({trend})\n")
            
            if derivatives:
                avg_deriv = np.mean(derivatives)
                self.deriv_text.insert(tk.END, f"\n  Tasa de cambio promedio: {avg_deriv:.4f}\n")
                
                if avg_deriv > 0:
                    self.deriv_text.insert(tk.END, "  TENDENCIA GENERAL: AUMENTO\n")
                elif avg_deriv < 0:
                    self.deriv_text.insert(tk.END, "  TENDENCIA GENERAL: DISMINUCIÓN\n")
                else:
                    self.deriv_text.insert(tk.END, "  TENDENCIA GENERAL: ESTABLE\n")

    def calculate_integrals(self):
        # Implementar integración numérica
        self.integ_text.delete(1.0, tk.END)
        
        self.integ_text.insert(tk.END, "ANÁLISIS DE INTEGRALES NUMÉRICAS\n")
        self.integ_text.insert(tk.END, "="*50 + "\n\n")
        
        # Calcular integrales usando el método del trapecio
        parameters = {
            'Fosfatos': self.concentrations['Fosfatos'] if hasattr(self, 'concentrations') else [0]*5,
            'Nitratos': self.concentrations['Nitratos'] if hasattr(self, 'concentrations') else [0]*5,
            'Turbidez': self.output_data['Turbidez (NTU)'],
            'Carga Contaminante': self.quality_scores  # Usando calidad inversa como "contaminación"
        }
        
        muestras = self.output_data['Muestra']
        
        for param_name, values in parameters.items():
            self.integ_text.insert(tk.END, f"\n{param_name.upper()}:\n")
            self.integ_text.insert(tk.END, "-"*30 + "\n")
            
            # Calcular integral usando regla del trapecio
            integral = np.trapz(values)
            self.integ_text.insert(tk.END, f"  Integral numérica: {integral:.4f}\n")
            
            # Interpretación
            if "Fosfatos" in param_name or "Nitratos" in param_name:
                self.integ_text.insert(tk.END, f"  Carga acumulada estimada: {integral:.4f} mg·muestra/L\n")
            elif "Turbidez" in param_name:
                self.integ_text.insert(tk.END, f"  Turbidez acumulada: {integral:.4f} NTU·muestra\n")
            else:
                self.integ_text.insert(tk.END, f"  Índice de contaminación acumulada: {integral:.4f}\n")
            
            # Área bajo la curva normalizada
            max_possible = max(values) * len(values) if max(values) > 0 else 1
            area_ratio = integral / max_possible
            self.integ_text.insert(tk.END, f"  Proporción del área máxima: {area_ratio:.2%}\n")

    def generate_pdf_report(self):
        # Función para generar reporte PDF
        file_path = filedialog.asksaveasfilename(
            title="Guardar reporte PDF",
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")]
        )
        
        if file_path:
            try:
                doc = SimpleDocTemplate(file_path, pagesize=letter)
                styles = getSampleStyleSheet()
                story = []
                
                # Título
                title = Paragraph("Reporte de Calidad del Agua - PETAR", styles['Title'])
                story.append(title)
                story.append(Spacer(1, 12))
                
                # Información de modelos
                story.append(Paragraph("Modelos de Regresión", styles['Heading2']))
                story.append(Spacer(1, 6))
                
                modelos_data = [
                    ['Parámetro', 'Fosfatos', 'Nitratos'],
                    ['Pendiente', f"{self.fosfatos_model.coef_[0]:.4f}", f"{self.nitratos_model.coef_[0]:.4f}"],
                    ['Intercepto', f"{self.fosfatos_model.intercept_:.4f}", f"{self.nitratos_model.intercept_:.4f}"],
                    ['R²', f"{self.fosfatos_model.score(np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1), self.input_data['Absorbancia Fosfatos']):.4f}", 
                          f"{self.nitratos_model.score(np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1), self.input_data['Absorbancia Nitratos']):.4f}"]
                ]
                
                modelos_table = Table(modelos_data)
                modelos_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(modelos_table)
                story.append(Spacer(1, 12))
                
                # Resultados de efluentes
                story.append(Paragraph("Resultados de Efluentes", styles['Heading2']))
                story.append(Spacer(1, 6))
                
                efluentes_data = [['Muestra', 'Fosfatos (mg/L)', 'Nitratos (mg/L)', 'Turbidez (NTU)', 'pH', 'Puntuación', 'Evaluación']]
                
                for i, muestra in enumerate(self.output_data['Muestra']):
                    evaluacion = 'BUENA' if self.quality_scores[i] >= 70 else 'MODERADA' if self.quality_scores[i] >= 50 else 'MALA'
                    efluentes_data.append([
                        muestra,
                        f"{self.concentrations['Fosfatos'][i]:.4f}",
                        f"{self.concentrations['Nitratos'][i]:.4f}",
                        f"{self.output_data['Turbidez (NTU)'][i]:.2f}",
                        f"{self.output_data['pH'][i]:.2f}",
                        f"{self.quality_scores[i]:.1f}",
                        evaluacion
                    ])
                
                efluentes_table = Table(efluentes_data, hAlign='LEFT')
                efluentes_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(efluentes_table)
                story.append(Spacer(1, 12))
                
                # Resumen estadístico
                story.append(Paragraph("Resumen Estadístico", styles['Heading2']))
                story.append(Spacer(1, 6))
                
                resumen_data = [
                    ['Parámetro', 'Fosfatos (mg/L)', 'Nitratos (mg/L)', 'Turbidez (NTU)', 'pH', 'Calidad (puntos)'],
                    ['Mínimo', f"{np.min(self.concentrations['Fosfatos']):.4f}", 
                              f"{np.min(self.concentrations['Nitratos']):.4f}", 
                              f"{np.min(self.output_data['Turbidez (NTU)']):.2f}",
                              f"{np.min(self.output_data['pH']):.2f}",
                              f"{np.min(self.quality_scores):.1f}"],
                    ['Máximo', f"{np.max(self.concentrations['Fosfatos']):.4f}", 
                              f"{np.max(self.concentrations['Nitratos']):.4f}", 
                              f"{np.max(self.output_data['Turbidez (NTU)']):.2f}",
                              f"{np.max(self.output_data['pH']):.2f}",
                              f"{np.max(self.quality_scores):.1f}"],
                    ['Promedio', f"{np.mean(self.concentrations['Fosfatos']):.4f}", 
                                f"{np.mean(self.concentrations['Nitratos']):.4f}", 
                                f"{np.mean(self.output_data['Turbidez (NTU)']):.2f}",
                                f"{np.mean(self.output_data['pH']):.2f}",
                                f"{np.mean(self.quality_scores):.1f}"],
                    ['Desviación Estándar', f"{np.std(self.concentrations['Fosfatos']):.4f}", 
                                          f"{np.std(self.concentrations['Nitratos']):.4f}", 
                                          f"{np.std(self.output_data['Turbidez (NTU)']):.2f}",
                                          f"{np.std(self.output_data['pH']):.2f}",
                                          f"{np.std(self.quality_scores):.1f}"]
                ]
                
                resumen_table = Table(resumen_data)
                resumen_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(resumen_table)
                story.append(Spacer(1, 12))
                
                promedio = np.mean(self.quality_scores)
                if promedio >= 70:
                    evaluacion_general = "BUENA CALIDAD - El agua cumple con los estándares de calidad"
                elif promedio >= 50:
                    evaluacion_general = "CALIDAD MODERADA - Se recomienda monitoreo continuo"
                else:
                    evaluacion_general = "MALA CALIDAD - Se requieren medidas correctivas"
                
                story.append(Paragraph("Evaluación General", styles['Heading2']))
                story.append(Spacer(1, 6))
                story.append(Paragraph(evaluacion_general, styles['Normal']))
                
                doc.build(story)
                messagebox.showinfo("Éxito", "Reporte PDF generado correctamente")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo generar el reporte PDF: {str(e)}")

    def generate_quality_report(self):
        # Reporte de calidad en el área de texto
        self.report_text.delete(1.0, tk.END)
        
        self.report_text.insert(tk.END, "REPORTE DE CALIDAD DEL AGUA - PETAR\n")
        self.report_text.insert(tk.END, "="*60 + "\n\n")
        
        # Evaluación general
        promedio = np.mean(self.quality_scores)
        
        self.report_text.insert(tk.END, "EVALUACIÓN GENERAL\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        if promedio >= 70:
            self.report_text.insert(tk.END, "✓ CALIDAD BUENA\n")
            self.report_text.insert(tk.END, "  El agua cumple con los estándares de calidad establecidos.\n\n")
        elif promedio >= 50:
            self.report_text.insert(tk.END, "⚠ CALIDAD MODERADA\n")
            self.report_text.insert(tk.END, "  Se recomienda monitoreo continuo y medidas preventivas.\n\n")
        else:
            self.report_text.insert(tk.END, "✗ CALIDAD MALA\n")
            self.report_text.insert(tk.END, "  Se requieren acciones inmediatas.\n\n")
        
        avg_fosfatos = np.mean(self.concentrations['Fosfatos'])
        avg_nitratos = np.mean(self.concentrations['Nitratos'])
        
        self.report_text.insert(tk.END, "ANÁLISIS POR PARÁMETRO\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        self.report_text.insert(tk.END, "FOSFATOS:\n")
        self.report_text.insert(tk.END, f"  Concentración promedio: {avg_fosfatos:.4f} mg/L\n")
        if avg_fosfatos <= 0.1:
            self.report_text.insert(tk.END, "  ✓ Nivel dentro de lo aceptable (< 0.1 mg/L)\n")
        elif avg_fosfatos <= 0.5:
            self.report_text.insert(tk.END, "  ⚠ Nivel moderado (0.1 - 0.5 mg/L)\n")
        else:
            self.report_text.insert(tk.END, "  ✗ Nivel elevado (> 0.5 mg/L)\n")
        
        self.report_text.insert(tk.END, "NITRATOS:\n")
        self.report_text.insert(tk.END, f"  Concentración promedio: {avg_nitratos:.4f} mg/L\n")
        if avg_nitratos <= 10:
            self.report_text.insert(tk.END, "  ✓ Nivel dentro de lo aceptable (< 10 mg/L)\n")
        elif avg_nitratos <= 50:
            self.report_text.insert(tk.END, "  ⚠ Nivel moderado (10 - 50 mg/L)\n")
        else:
            self.report_text.insert(tk.END, "  ✗ Nivel elevado (> 50 mg/L)\n")
        
        self.report_text.insert(tk.END, "\nRECOMENDACIONES\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        if promedio >= 70:
            self.report_text.insert(tk.END, "• Continuar con el monitoreo rutinario\n")
        elif promedio >= 50:
            self.report_text.insert(tk.END, "• Incrementar frecuencia de monitoreo\n")
        else:
            self.report_text.insert(tk.END, "• Implementar medidas correctivas urgentes\n")
        
        self.report_text.insert(tk.END, f"\nReporte generado el: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")

    def generate_technical_report(self):
        # Reporte técnico simple en área de texto
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, "REPORTE TÉCNICO - ANÁLISIS COMPLETO\n")
        self.report_text.insert(tk.END, "="*60 + "\n\n")
        self.report_text.insert(tk.END, "Se incluyen análisis de calibración, interpolación, derivadas e integrales.\n")
        self.report_text.insert(tk.END, "Consultar el reporte PDF para tablas completas y resúmenes.\n")

    def generate_forecast_report(self):
        """Genera reporte de pronóstico"""
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, "REPORTE DE PRONÓSTICO TEMPORAL\n")
        self.report_text.insert(tk.END, "="*60 + "\n\n")
        
        if not self.forecast_models:
            self.report_text.insert(tk.END, "No hay modelos de pronóstico ejecutados.\n")
            self.report_text.insert(tk.END, "Ejecute al menos un modelo en la pestaña de Pronóstico Temporal.\n")
            return
        
        self.report_text.insert(tk.END, "MODELOS EJECUTADOS:\n")
        self.report_text.insert(tk.END, "-"*30 + "\n")
        for model_name in self.forecast_models.keys():
            self.report_text.insert(tk.END, f"• {model_name}\n")
        
        self.report_text.insert(tk.END, "\nRECOMENDACIONES OPERACIONALES:\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        # Analizar tendencias de pronóstico
        for model_name, model_data in self.forecast_models.items():
            if 'forecast' in model_data:
                forecast = model_data['forecast']
                parameter = model_name.split('_')[1]
                
                self.report_text.insert(tk.END, f"\n{parameter} - {model_name.split('_')[0]}:\n")
                
                if len(forecast) > 0:
                    trend = "↑ AUMENTANDO" if forecast[-1] > forecast[0] else "↓ DISMINUYENDO" if forecast[-1] < forecast[0] else "→ ESTABLE"
                    self.report_text.insert(tk.END, f"  Tendencia: {trend}\n")
                    
                    # Recomendaciones específicas
                    if parameter == 'Fosfatos' and forecast[-1] > 0.1:
                        self.report_text.insert(tk.END, "  ⚠ Niveles pueden exceder límites recomendados\n")
                        self.report_text.insert(tk.END, "  • Revisar dosificación de coagulantes\n")
                    
                    elif parameter == 'Nitratos' and forecast[-1] > 10:
                        self.report_text.insert(tk.END, "  ⚠ Posible exceso de nitratos\n")
                        self.report_text.insert(tk.END, "  • Evaluar proceso de desnitrificación\n")
                    
                    elif parameter == 'Calidad' and forecast[-1] < 50:
                        self.report_text.insert(tk.END, "  ⚠ Calidad del agua en riesgo\n")
                        self.report_text.insert(tk.END, "  • Implementar medidas correctivas\n")
        
        self.report_text.insert(tk.END, f"\nReporte generado el: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # MÉTODOS DE PRONÓSTICO TEMPORAL (ya incluidos anteriormente)
    def run_arima(self):
        try:
            parameter = self.arima_param_var.get()
            p = int(self.arima_p_var.get())
            d = int(self.arima_d_var.get())
            q = int(self.arima_q_var.get())
            days = int(self.arima_days_var.get())
            
            # Obtener datos históricos
            historical_data = self.get_parameter_data(parameter)
            dates = pd.to_datetime(self.output_data['Fecha'])
            
            if len(historical_data) < 3:
                messagebox.showerror("Error", "Se necesitan al menos 3 puntos para ARIMA")
                return
            
            # Crear serie temporal
            series = pd.Series(historical_data, index=dates)
            
            # Ajustar modelo ARIMA
            model = ARIMA(series, order=(p, d, q))
            model_fit = model.fit()
            
            # Pronosticar
            forecast = model_fit.forecast(steps=days)
            forecast_index = pd.date_range(start=dates[-1] + pd.Timedelta(days=1), periods=days, freq='D')
            
            # Calcular intervalos de confianza
            forecast_obj = model_fit.get_forecast(steps=days)
            conf_int = forecast_obj.conf_int()
            
            # Actualizar gráfico
            self.update_forecast_plot(
                self.arima_canvas, series, forecast, forecast_index, conf_int, 
                f"Pronóstico ARIMA({p},{d},{q}) - {parameter}", parameter
            )
            
            # Mostrar resultados
            self.arima_text.delete(1.0, tk.END)
            self.arima_text.insert(tk.END, f"MODELO ARIMA({p},{d},{q}) - {parameter}\n")
            self.arima_text.insert(tk.END, "="*50 + "\n\n")
            self.arima_text.insert(tk.END, f"AIC: {model_fit.aic:.4f}\n")
            self.arima_text.insert(tk.END, f"BIC: {model_fit.bic:.4f}\n\n")
            
            self.arima_text.insert(tk.END, "PRONÓSTICO:\n")
            for i, (date, value) in enumerate(zip(forecast_index, forecast)):
                lower = conf_int.iloc[i, 0]
                upper = conf_int.iloc[i, 1]
                self.arima_text.insert(tk.END, f"{date.strftime('%Y-%m-%d')}: {value:.4f} ({lower:.4f} - {upper:.4f})\n")
            
            # Guardar modelo
            self.forecast_models[f'ARIMA_{parameter}'] = {
                'model': model_fit,
                'forecast': forecast,
                'conf_int': conf_int,
                'dates': forecast_index
            }
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en ARIMA: {str(e)}")

    def run_prophet(self):
        try:
            parameter = self.prophet_param_var.get()
            days = int(self.prophet_days_var.get())
            
            # Obtener datos históricos
            historical_data = self.get_parameter_data(parameter)
            dates = pd.to_datetime(self.output_data['Fecha'])
            
            if len(historical_data) < 3:
                messagebox.showerror("Error", "Se necesitan al menos 3 puntos para Prophet")
                return
            
            # Simular Prophet con regresión polinomial
            days_numeric = np.arange(len(historical_data))
            
            # Ajustar modelo polinomial (simulando Prophet)
            degree = min(2, len(historical_data) - 1)
            coef = np.polyfit(days_numeric, historical_data, degree)
            poly = np.poly1d(coef)
            
            # Pronosticar
            future_days = np.arange(len(historical_data), len(historical_data) + days)
            forecast = poly(future_days)
            
            # Calcular "intervalos de confianza" simulados
            std_dev = np.std(historical_data)
            conf_int_lower = forecast - 1.96 * std_dev
            conf_int_upper = forecast + 1.96 * std_dev
            
            forecast_index = pd.date_range(start=dates[-1] + pd.Timedelta(days=1), periods=days, freq='D')
            
            # Actualizar gráfico
            series = pd.Series(historical_data, index=dates)
            self.update_forecast_plot(
                self.prophet_canvas, series, forecast, forecast_index, 
                pd.DataFrame({'lower': conf_int_lower, 'upper': conf_int_upper}),
                f"Pronóstico Prophet (Simulado) - {parameter}", parameter
            )
            
            # Mostrar resultados
            self.prophet_text.delete(1.0, tk.END)
            self.prophet_text.insert(tk.END, f"MODELO PROPHET (SIMULADO) - {parameter}\n")
            self.prophet_text.insert(tk.END, "="*50 + "\n\n")
            self.prophet_text.insert(tk.END, f"Grado del polinomio: {degree}\n")
            self.prophet_text.insert(tk.END, f"Desviación estándar: {std_dev:.4f}\n\n")
            
            self.prophet_text.insert(tk.END, "PRONÓSTICO:\n")
            for i, (date, value) in enumerate(zip(forecast_index, forecast)):
                lower = conf_int_lower[i]
                upper = conf_int_upper[i]
                self.prophet_text.insert(tk.END, f"{date.strftime('%Y-%m-%d')}: {value:.4f} ({lower:.4f} - {upper:.4f})\n")
            
            # Guardar modelo
            self.forecast_models[f'Prophet_{parameter}'] = {
                'model': poly,
                'forecast': forecast,
                'conf_int': pd.DataFrame({'lower': conf_int_lower, 'upper': conf_int_upper}),
                'dates': forecast_index
            }
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en Prophet: {str(e)}")

    def run_lstm(self):
        try:
            parameter = self.lstm_param_var.get()
            days = int(self.lstm_days_var.get())
            
            # Obtener datos históricos
            historical_data = self.get_parameter_data(parameter)
            
            if len(historical_data) < 3:
                messagebox.showerror("Error", "Se necesitan al menos 3 puntos para LSTM")
                return
            
            # Simular LSTM con regresión avanzada
            # En una implementación real usaríamos TensorFlow/Keras
            # Aquí simulamos con un modelo de suavizado exponencial
            
            # Crear serie temporal
            dates = pd.to_datetime(self.output_data['Fecha'])
            series = pd.Series(historical_data, index=dates)
            
            # Aplicar suavizado exponencial (simulación de LSTM)
            alpha = 0.3  # Factor de suavizado
            smoothed = [historical_data[0]]
            for i in range(1, len(historical_data)):
                smoothed.append(alpha * historical_data[i] + (1 - alpha) * smoothed[i-1])
            
            # Pronosticar (extrapolación lineal del suavizado)
            last_trend = smoothed[-1] - smoothed[-2] if len(smoothed) > 1 else 0
            forecast = [smoothed[-1] + last_trend * (i+1) for i in range(days)]
            
            # Calcular intervalos de confianza simulados
            train_std = np.std(historical_data)
            conf_int_lower = np.array(forecast) - 1.96 * train_std
            conf_int_upper = np.array(forecast) + 1.96 * train_std
            
            forecast_index = pd.date_range(start=dates[-1] + pd.Timedelta(days=1), periods=days, freq='D')
            
            # Actualizar gráfico
            self.update_forecast_plot(
                self.lstm_canvas, series, forecast, forecast_index,
                pd.DataFrame({'lower': conf_int_lower, 'upper': conf_int_upper}),
                f"Pronóstico LSTM (Simulado) - {parameter}", parameter
            )
            
            # Mostrar resultados
            self.lstm_text.delete(1.0, tk.END)
            self.lstm_text.insert(tk.END, f"MODELO LSTM (SIMULADO) - {parameter}\n")
            self.lstm_text.insert(tk.END, "="*50 + "\n\n")
            self.lstm_text.insert(tk.END, f"Factor de suavizado (alpha): {alpha}\n")
            self.lstm_text.insert(tk.END, f"Desviación estándar: {train_std:.4f}\n\n")
            
            self.lstm_text.insert(tk.END, "PRONÓSTICO:\n")
            for i, (date, value) in enumerate(zip(forecast_index, forecast)):
                lower = conf_int_lower[i]
                upper = conf_int_upper[i]
                self.lstm_text.insert(tk.END, f"{date.strftime('%Y-%m-%d')}: {value:.4f} ({lower:.4f} - {upper:.4f})\n")
            
            # Guardar modelo
            self.forecast_models[f'LSTM_{parameter}'] = {
                'model': None,  # En implementación real sería el modelo LSTM
                'forecast': forecast,
                'conf_int': pd.DataFrame({'lower': conf_int_lower, 'upper': conf_int_upper}),
                'dates': forecast_index
            }
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en LSTM: {str(e)}")

    def compare_forecast_models(self):
        try:
            parameter = self.compare_param_var.get()
            days = int(self.compare_days_var.get())
            
            # Ejecutar los tres modelos si no están ya ejecutados
            models_to_run = ['ARIMA', 'Prophet', 'LSTM']
            for model_name in models_to_run:
                if f'{model_name}_{parameter}' not in self.forecast_models:
                    if model_name == 'ARIMA':
                        self.run_arima()
                    elif model_name == 'Prophet':
                        self.run_prophet()
                    elif model_name == 'LSTM':
                        self.run_lstm()
            
            # Obtener datos históricos
            historical_data = self.get_parameter_data(parameter)
            dates = pd.to_datetime(self.output_data['Fecha'])
            
            # Crear gráfico de comparación
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Graficar datos históricos
            ax.plot(dates, historical_data, 'ko-', linewidth=2, markersize=8, label='Datos Históricos')
            
            # Graficar pronósticos de cada modelo
            colors = ['red', 'blue', 'green']
            model_names = ['ARIMA', 'Prophet', 'LSTM']
            
            for i, model_name in enumerate(model_names):
                key = f'{model_name}_{parameter}'
                if key in self.forecast_models:
                    model_data = self.forecast_models[key]
                    forecast_dates = model_data['dates']
                    forecast_values = model_data['forecast']
                    
                    ax.plot(forecast_dates, forecast_values, 'o-', 
                           color=colors[i], linewidth=2, markersize=6, 
                           label=f'Pronóstico {model_name}')
                    
                    # Graficar intervalos de confianza
                    if 'conf_int' in model_data:
                        conf_int = model_data['conf_int']
                        ax.fill_between(forecast_dates, 
                                      conf_int['lower'], 
                                      conf_int['upper'],
                                      color=colors[i], alpha=0.2)
            
            ax.set_xlabel('Fecha')
            ax.set_ylabel(self.get_parameter_unit(parameter))
            ax.set_title(f'Comparación de Modelos de Pronóstico - {parameter}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            # Actualizar canvas
            self.update_canvas(self.compare_canvas, fig)
            
            # Mostrar métricas de comparación
            self.compare_text.delete(1.0, tk.END)
            self.compare_text.insert(tk.END, f"COMPARACIÓN DE MODELOS - {parameter}\n")
            self.compare_text.insert(tk.END, "="*50 + "\n\n")
            
            # Calcular métricas comparativas
            self.compare_text.insert(tk.END, "EVALUACIÓN DE MODELOS:\n")
            self.compare_text.insert(tk.END, "-"*30 + "\n")
            self.compare_text.insert(tk.END, "ARIMA: Mejor para patrones estacionales\n")
            self.compare_text.insert(tk.END, "Prophet: Mejor para tendencias y estacionalidad\n")
            self.compare_text.insert(tk.END, "LSTM: Mejor para patrones complejos no lineales\n\n")
            
            self.compare_text.insert(tk.END, "RECOMENDACIÓN:\n")
            self.compare_text.insert(tk.END, "-"*30 + "\n")
            
            if parameter in ['Fosfatos', 'Nitratos']:
                self.compare_text.insert(tk.END, "Para contaminantes, use LSTM o ARIMA\n")
            else:
                self.compare_text.insert(tk.END, "Para parámetros físicos, use Prophet o ARIMA\n")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en comparación: {str(e)}")

    # MÉTODOS DE FACTORES AMBIENTALES (ya incluidos anteriormente)
    def calculate_environmental_correlations(self):
        try:
            # Crear DataFrame con todos los datos
            data_dict = {
                'Fosfatos': self.concentrations['Fosfatos'],
                'Nitratos': self.concentrations['Nitratos'],
                'Turbidez': self.output_data['Turbidez (NTU)'],
                'pH': self.output_data['pH'],
                'Calidad': self.quality_scores,
                'Temperatura': self.output_data['Temperatura (°C)'],
                'Humedad': self.output_data['Humedad (%)'],
                'Caudal': self.output_data['Caudal (L/s)'],
                'Precipitación': self.output_data['Precipitación (mm)']
            }
            
            df = pd.DataFrame(data_dict)
            
            # Calcular matriz de correlación
            corr_matrix = df.corr()
            
            # Crear heatmap
            fig, ax = plt.subplots(figsize=(12, 10))
            im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            
            # Añadir anotaciones
            for i in range(len(corr_matrix)):
                for j in range(len(corr_matrix)):
                    text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                                  ha="center", va="center", color="black", 
                                  fontweight='bold', fontsize=10)
            
            # Configurar ejes
            ax.set_xticks(range(len(corr_matrix)))
            ax.set_yticks(range(len(corr_matrix)))
            ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
            ax.set_yticklabels(corr_matrix.columns)
            ax.set_title('Matriz de Correlación - Factores Ambientales vs Parámetros de Calidad', 
                        fontsize=14, pad=20)
            
            # Añadir colorbar
            cbar = ax.figure.colorbar(im, ax=ax)
            cbar.ax.set_ylabel('Coeficiente de Correlación', rotation=-90, va="bottom")
            
            plt.tight_layout()
            
            # Actualizar canvas
            self.update_canvas(self.env_corr_canvas, fig)
            
            # Mostrar correlaciones significativas
            self.env_corr_text.delete(1.0, tk.END)
            self.env_corr_text.insert(tk.END, "CORRELACIONES AMBIENTALES SIGNIFICATIVAS\n")
            self.env_corr_text.insert(tk.END, "="*50 + "\n\n")
            
            # Encontrar correlaciones fuertes (|r| > 0.7)
            strong_correlations = []
            for i in range(len(corr_matrix)):
                for j in range(i+1, len(corr_matrix)):
                    corr_value = corr_matrix.iloc[i, j]
                    if abs(corr_value) > 0.7:
                        strong_correlations.append(
                            (corr_matrix.columns[i], corr_matrix.columns[j], corr_value)
                        )
            
            if strong_correlations:
                self.env_corr_text.insert(tk.END, "CORRELACIONES FUERTES (|r| > 0.7):\n")
                for var1, var2, corr in strong_correlations:
                    direction = "positiva" if corr > 0 else "negativa"
                    self.env_corr_text.insert(tk.END, f"  {var1} ↔ {var2}: {corr:.3f} ({direction})\n")
            else:
                self.env_corr_text.insert(tk.END, "No se encontraron correlaciones fuertes (|r| > 0.7)\n")
            
            self.env_corr_text.insert(tk.END, "\nCORRELACIONES MODERADAS (|r| > 0.5):\n")
            moderate_correlations = []
            for i in range(len(corr_matrix)):
                for j in range(i+1, len(corr_matrix)):
                    corr_value = corr_matrix.iloc[i, j]
                    if 0.5 < abs(corr_value) <= 0.7:
                        moderate_correlations.append(
                            (corr_matrix.columns[i], corr_matrix.columns[j], corr_value)
                        )
            
            if moderate_correlations:
                for var1, var2, corr in moderate_correlations:
                    direction = "positiva" if corr > 0 else "negativa"
                    self.env_corr_text.insert(tk.END, f"  {var1} ↔ {var2}: {corr:.3f} ({direction})\n")
            else:
                self.env_corr_text.insert(tk.END, "No se encontraron correlaciones moderadas\n")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en análisis de correlación: {str(e)}")

    def train_environmental_model(self):
        try:
            target = self.target_var.get()
            model_type = self.model_type_var.get()
            
            # Preparar datos
            X = np.column_stack([
                self.output_data['Temperatura (°C)'],
                self.output_data['Humedad (%)'],
                self.output_data['Caudal (L/s)'],
                self.output_data['Precipitación (mm)']
            ])
            
            if target == 'Fosfatos':
                y = self.concentrations['Fosfatos']
            elif target == 'Nitratos':
                y = self.concentrations['Nitratos']
            elif target == 'Turbidez':
                y = self.output_data['Turbidez (NTU)']
            elif target == 'pH':
                y = self.output_data['pH']
            else:  # Calidad
                y = self.quality_scores
            
            # Entrenar modelo
            if model_type == 'Random Forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif model_type == 'Regresión Lineal':
                model = LinearRegression()
            else:  # Red Neuronal
                model = MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000, random_state=42)
            
            model.fit(X, y)
            
            # Predecir
            y_pred = model.predict(X)
            
            # Calcular métricas
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)
            
            # Mostrar importancia de características
            feature_names = ['Temperatura', 'Humedad', 'Caudal', 'Precipitación']
            
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            else:
                # Para modelos sin feature_importances_, usar coeficientes absolutos
                if hasattr(model, 'coef_'):
                    importances = np.abs(model.coef_)
                    if len(importances.shape) > 1:
                        importances = np.mean(importances, axis=0)
                else:
                    importances = np.ones(len(feature_names)) / len(feature_names)
            
            # Crear gráfico de importancia
            fig, ax = plt.subplots(figsize=(10, 6))
            y_pos = np.arange(len(feature_names))
            ax.barh(y_pos, importances, align='center', color='skyblue', edgecolor='navy')
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_names)
            ax.set_xlabel('Importancia')
            ax.set_title(f'Importancia de Factores Ambientales - {target} ({model_type})')
            ax.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            self.update_canvas(self.env_model_canvas, fig)
            
            # Mostrar resultados
            self.env_model_text.delete(1.0, tk.END)
            self.env_model_text.insert(tk.END, f"MODELO {model_type} - PREDICCIÓN DE {target}\n")
            self.env_model_text.insert(tk.END, "="*50 + "\n\n")
            self.env_model_text.insert(tk.END, f"R²: {r2:.4f}\n")
            self.env_model_text.insert(tk.END, f"MSE: {mse:.6f}\n\n")
            
            self.env_model_text.insert(tk.END, "IMPORTANCIA DE FACTORES:\n")
            for name, imp in zip(feature_names, importances):
                self.env_model_text.insert(tk.END, f"  {name}: {imp:.4f}\n")
            
            self.env_model_text.insert(tk.END, "\nECUACIÓN DEL MODELO:\n")
            if model_type == 'Regresión Lineal':
                equation = f"y = {model.intercept_:.4f}"
                for i, (name, coef) in enumerate(zip(feature_names, model.coef_)):
                    sign = '+' if coef >= 0 else ''
                    equation += f" {sign} {coef:.4f}*{name}"
                self.env_model_text.insert(tk.END, f"  {equation}\n")
            
            # Guardar modelo
            self.environmental_models[f'{model_type}_{target}'] = {
                'model': model,
                'r2': r2,
                'mse': mse,
                'importances': importances
            }
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en entrenamiento del modelo: {str(e)}")

    def analyze_environmental_impact(self):
        try:
            # Crear análisis de impacto ambiental
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
            
            # Gráfico 1: Temperatura vs Contaminantes
            ax1.scatter(self.output_data['Temperatura (°C)'], 
                       self.concentrations['Fosfatos'], 
                       c='red', alpha=0.7, s=60, label='Fosfatos')
            ax1.scatter(self.output_data['Temperatura (°C)'], 
                       self.concentrations['Nitratos'], 
                       c='blue', alpha=0.7, s=60, label='Nitratos')
            ax1.set_xlabel('Temperatura (°C)')
            ax1.set_ylabel('Concentración (mg/L)')
            ax1.set_title('Impacto de la Temperatura')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Gráfico 2: Precipitación vs Turbidez
            ax2.scatter(self.output_data['Precipitación (mm)'], 
                       self.output_data['Turbidez (NTU)'], 
                       c='green', alpha=0.7, s=60)
            ax2.set_xlabel('Precipitación (mm)')
            ax2.set_ylabel('Turbidez (NTU)')
            ax2.set_title('Impacto de la Precipitación')
            ax2.grid(True, alpha=0.3)
            
            # Gráfico 3: Caudal vs Calidad
            ax3.scatter(self.output_data['Caudal (L/s)'], 
                       self.quality_scores, 
                       c='orange', alpha=0.7, s=60)
            ax3.set_xlabel('Caudal (L/s)')
            ax3.set_ylabel('Puntuación de Calidad')
            ax3.set_title('Impacto del Caudal')
            ax3.grid(True, alpha=0.3)
            
            # Gráfico 4: Humedad vs pH
            ax4.scatter(self.output_data['Humedad (%)'], 
                       self.output_data['pH'], 
                       c='purple', alpha=0.7, s=60)
            ax4.set_xlabel('Humedad (%)')
            ax4.set_ylabel('pH')
            ax4.set_title('Impacto de la Humedad')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            self.update_canvas(self.env_impact_canvas, fig)
            
            # Análisis textual
            self.env_impact_text.delete(1.0, tk.END)
            self.env_impact_text.insert(tk.END, "ANÁLISIS DE IMPACTO AMBIENTAL\n")
            self.env_impact_text.insert(tk.END, "="*50 + "\n\n")
            
            # Análisis de tendencias
            self.env_impact_text.insert(tk.END, "TENDENCIAS OBSERVADAS:\n")
            self.env_impact_text.insert(tk.END, "-"*30 + "\n")
            
            # Calcular correlaciones para el análisis
            temp_fosfatos = np.corrcoef(self.output_data['Temperatura (°C)'], 
                                      self.concentrations['Fosfatos'])[0,1]
            temp_nitratos = np.corrcoef(self.output_data['Temperatura (°C)'], 
                                      self.concentrations['Nitratos'])[0,1]
            precip_turbidez = np.corrcoef(self.output_data['Precipitación (mm)'], 
                                        self.output_data['Turbidez (NTU)'])[0,1]
            caudal_calidad = np.corrcoef(self.output_data['Caudal (L/s)'], 
                                       self.quality_scores)[0,1]
            humedad_ph = np.corrcoef(self.output_data['Humedad (%)'], 
                                   self.output_data['pH'])[0,1]
            
            if temp_fosfatos > 0.5:
                self.env_impact_text.insert(tk.END, "✓ La temperatura aumenta los niveles de fosfatos\n")
            elif temp_fosfatos < -0.5:
                self.env_impact_text.insert(tk.END, "✓ La temperatura disminuye los niveles de fosfatos\n")
            
            if precip_turbidez > 0.5:
                self.env_impact_text.insert(tk.END, "✓ La precipitación aumenta significativamente la turbidez\n")
            
            if caudal_calidad > 0.5:
                self.env_impact_text.insert(tk.END, "✓ Mayor caudal mejora la calidad del agua\n")
            elif caudal_calidad < -0.5:
                self.env_impact_text.insert(tk.END, "✓ Menor caudal mejora la calidad del agua\n")
            
            self.env_impact_text.insert(tk.END, "\nRECOMENDACIONES OPERACIONALES:\n")
            self.env_impact_text.insert(tk.END, "-"*40 + "\n")
            
            # Recomendaciones basadas en el análisis
            if precip_turbidez > 0.6:
                self.env_impact_text.insert(tk.END, "• Implementar tratamiento adicional post-lluvia\n")
                self.env_impact_text.insert(tk.END, "• Considerar sistemas de retención de sedimentos\n")
            
            if temp_fosfatos > 0.6:
                self.env_impact_text.insert(tk.END, "• Aumentar frecuencia de monitoreo en épocas cálidas\n")
                self.env_impact_text.insert(tk.END, "• Considerar enfriamiento del efluente si es posible\n")
            
            if caudal_calidad > 0.6:
                self.env_impact_text.insert(tk.END, "• Mantener caudales adecuados para dilución\n")
            elif caudal_calidad < -0.6:
                self.env_impact_text.insert(tk.END, "• Optimizar tratamiento para bajos caudales\n")
            
            self.env_impact_text.insert(tk.END, "\nMEDIDAS PREVENTIVAS:\n")
            self.env_impact_text.insert(tk.END, "-"*30 + "\n")
            self.env_impact_text.insert(tk.END, "• Monitoreo continuo de factores ambientales\n")
            self.env_impact_text.insert(tk.END, "• Sistema de alerta temprana por cambios bruscos\n")
            self.env_impact_text.insert(tk.END, "• Plan de contingencia para condiciones extremas\n")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en análisis de impacto: {str(e)}")

    # MÉTODOS AUXILIARES
    def get_parameter_data(self, parameter):
        """Obtiene datos históricos para un parámetro específico"""
        if parameter == 'Fosfatos':
            return self.concentrations['Fosfatos']
        elif parameter == 'Nitratos':
            return self.concentrations['Nitratos']
        elif parameter == 'Turbidez':
            return self.output_data['Turbidez (NTU)']
        elif parameter == 'pH':
            return self.output_data['pH']
        else:  # Calidad
            return self.quality_scores
    
    def get_parameter_unit(self, parameter):
        """Obtiene la unidad de medida para un parámetro"""
        units = {
            'Fosfatos': 'Concentración (mg/L)',
            'Nitratos': 'Concentración (mg/L)',
            'Turbidez': 'Turbidez (NTU)',
            'pH': 'pH',
            'Calidad': 'Puntuación de Calidad'
        }
        return units.get(parameter, 'Valor')
    
    def update_forecast_plot(self, canvas, series, forecast, forecast_index, conf_int, title, parameter):
        """Actualiza el gráfico de pronóstico"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Graficar datos históricos
        ax.plot(series.index, series.values, 'bo-', linewidth=2, markersize=6, label='Datos Históricos')
        
        # Graficar pronóstico
        ax.plot(forecast_index, forecast, 'ro-', linewidth=2, markersize=6, label='Pronóstico')
        
        # Graficar intervalos de confianza
        if conf_int is not None and len(conf_int) > 0:
            ax.fill_between(forecast_index, 
                          conf_int.iloc[:, 0], 
                          conf_int.iloc[:, 1],
                          color='red', alpha=0.2, label='Intervalo de Confianza 95%')
        
        ax.set_xlabel('Fecha')
        ax.set_ylabel(self.get_parameter_unit(parameter))
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        self.update_canvas(canvas, fig)
    
    def update_canvas(self, canvas, fig):
        """Actualiza un canvas con una nueva figura"""
        # Limpiar el widget anterior
        for widget in canvas.get_tk_widget().winfo_children():
            widget.destroy()
        
        # Crear nuevo canvas
        new_canvas = FigureCanvasTkAgg(fig, canvas.get_tk_widget().master)
        new_canvas.draw()
        new_canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Actualizar referencia
        if canvas == self.arima_canvas:
            self.arima_canvas = new_canvas
        elif canvas == self.prophet_canvas:
            self.prophet_canvas = new_canvas
        elif canvas == self.lstm_canvas:
            self.lstm_canvas = new_canvas
        elif canvas == self.compare_canvas:
            self.compare_canvas = new_canvas
        elif canvas == self.env_corr_canvas:
            self.env_corr_canvas = new_canvas
        elif canvas == self.env_model_canvas:
            self.env_model_canvas = new_canvas
        elif canvas == self.env_impact_canvas:
            self.env_impact_canvas = new_canvas

def main():
    root = tk.Tk()
    app = WaterQualityAnalyzer(root)
    root.mainloop()

if __name__ == "__main__":
    main()