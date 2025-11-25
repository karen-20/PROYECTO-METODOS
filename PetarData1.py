import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import io

class WaterQualityAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Analizador de Calidad del Agua - PETAR")
        self.root.geometry("1200x800")
        
        # Datos de entrada
        self.input_data = {
            'Concentración (mg/L)': [0, 1, 2, 3, 4, 5],
            'Absorbancia Fosfatos': [0.000, 0.082, 0.120, 0.184, 0.211, 0.323],
            'Absorbancia Nitratos': [0.000, 0.031, 0.053, 0.070, 0.094, 0.151]
        }
        
        # Datos de salida
        self.output_data = {
            'Muestra': ['Efluente 1', 'Efluente 2', 'Efluente 3', 'Efluente 4', 'Efluente 5'],
            'Absorbancia Fosfatos': [-0.0258, -0.0368, -0.0423, -0.0478, -0.0527],
            'Absorbancia Nitratos': [0.0260, 0.0121, -0.0018, -0.0157, -0.0282]
        }
        
        # Modelos de regresión
        self.fosfatos_model = None
        self.nitratos_model = None
        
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
        
        # Pestaña de reportes
        reports_frame = ttk.Frame(notebook)
        notebook.add(reports_frame, text="Reportes")
        self.setup_reports_tab(reports_frame)
    
    def setup_data_tab(self, parent):
        # Datos de entrada
        input_label = ttk.Label(parent, text="Datos de Entrada (Curva de Calibración)", font=('Arial', 12, 'bold'))
        input_label.grid(row=0, column=0, columnspan=2, pady=10)
        
        input_df = pd.DataFrame(self.input_data)
        input_table = self.create_table(parent, input_df, 1, 0)
        
        # Datos de salida
        output_label = ttk.Label(parent, text="Datos de Salida (Efluentes)", font=('Arial', 12, 'bold'))
        output_label.grid(row=0, column=2, columnspan=2, pady=10)
        
        output_df = pd.DataFrame(self.output_data)
        output_table = self.create_table(parent, output_df, 1, 2)
        
        # Botones de acción
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=2, column=0, columnspan=4, pady=20)
        
        ttk.Button(button_frame, text="Cargar Datos", command=self.load_data).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Actualizar Análisis", command=self.analyze_data).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Exportar Datos", command=self.export_data).pack(side='left', padx=5)
    
    def setup_analysis_tab(self, parent):
        # Frame para resultados
        results_frame = ttk.LabelFrame(parent, text="Resultados del Análisis")
        results_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Texto para mostrar resultados
        self.results_text = tk.Text(results_frame, height=20, width=100)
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
    
    def setup_reports_tab(self, parent):
        # Frame para reportes
        reports_frame = ttk.Frame(parent)
        reports_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Botones de acción
        ttk.Button(reports_frame, text="Generar Reporte PDF", command=self.generate_pdf_report).pack(pady=10)
        ttk.Button(reports_frame, text="Generar Reporte de Calidad", command=self.generate_quality_report).pack(pady=10)
        
        # Área de texto para mostrar reportes
        self.report_text = tk.Text(reports_frame, height=20, width=100)
        scrollbar = ttk.Scrollbar(reports_frame, orient='vertical', command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=scrollbar.set)
        
        self.report_text.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        scrollbar.pack(side='right', fill='y', padx=5, pady=5)
    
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
        for i, row in dataframe.iterrows():
            tree.insert("", "end", values=list(row))
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        return tree
    
    def create_calibration_plot(self, parent):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        
        # Gráfico de fosfatos
        x_fosfatos = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_fosfatos = self.input_data['Absorbancia Fosfatos']
        
        ax1.scatter(x_fosfatos, y_fosfatos, color='blue', label='Datos')
        
        if self.fosfatos_model:
            x_range = np.linspace(0, 5, 100).reshape(-1, 1)
            y_pred = self.fosfatos_model.predict(x_range)
            ax1.plot(x_range, y_pred, color='red', label='Regresión')
        
        ax1.set_xlabel('Concentración (mg/L)')
        ax1.set_ylabel('Absorbancia')
        ax1.set_title('Curva de Calibración - Fosfatos')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfico de nitratos
        x_nitratos = np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1)
        y_nitratos = self.input_data['Absorbancia Nitratos']
        
        ax2.scatter(x_nitratos, y_nitratos, color='green', label='Datos')
        
        if self.nitratos_model:
            x_range = np.linspace(0, 5, 100).reshape(-1, 1)
            y_pred = self.nitratos_model.predict(x_range)
            ax2.plot(x_range, y_pred, color='red', label='Regresión')
        
        ax2.set_xlabel('Concentración (mg/L)')
        ax2.set_ylabel('Absorbancia')
        ax2.set_title('Curva de Calibración - Nitratos')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_concentration_plot(self, parent):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        
        if hasattr(self, 'concentrations'):
            # Gráfico de concentraciones de fosfatos
            muestras = self.output_data['Muestra']
            conc_fosfatos = self.concentrations['Fosfatos']
            
            bars1 = ax1.bar(muestras, conc_fosfatos, color='lightblue', alpha=0.7)
            ax1.set_xlabel('Muestras')
            ax1.set_ylabel('Concentración (mg/L)')
            ax1.set_title('Concentración de Fosfatos en Efluentes')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)
            
            # Añadir valores en las barras
            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom')
            
            # Gráfico de concentraciones de nitratos
            conc_nitratos = self.concentrations['Nitratos']
            
            bars2 = ax2.bar(muestras, conc_nitratos, color='lightgreen', alpha=0.7)
            ax2.set_xlabel('Muestras')
            ax2.set_ylabel('Concentración (mg/L)')
            ax2.set_title('Concentración de Nitratos en Efluentes')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3)
            
            # Añadir valores en las barras
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        return canvas
    
    def create_quality_plot(self, parent):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if hasattr(self, 'quality_scores'):
            muestras = self.output_data['Muestra']
            scores = self.quality_scores
            
            colors = ['green' if score >= 70 else 'orange' if score >= 50 else 'red' for score in scores]
            
            bars = ax.bar(muestras, scores, color=colors, alpha=0.7)
            ax.set_xlabel('Muestras')
            ax.set_ylabel('Puntuación de Calidad')
            ax.set_title('Calidad del Agua en Efluentes')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 100)
            
            # Añadir línea de referencia
            ax.axhline(y=70, color='green', linestyle='--', alpha=0.7, label='Buena Calidad (>70)')
            ax.axhline(y=50, color='orange', linestyle='--', alpha=0.7, label='Calidad Moderada (50-70)')
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Mala Calidad (<50)')
            ax.legend()
            
            # Añadir valores en las barras
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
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
        
        # Calcular concentraciones en efluentes
        absorbancia_fosfatos = np.array(self.output_data['Absorbancia Fosfatos']).reshape(-1, 1)
        absorbancia_nitratos = np.array(self.output_data['Absorbancia Nitratos']).reshape(-1, 1)
        
        # Para valores negativos de absorbancia, establecer concentración a 0
        conc_fosfatos = np.maximum(0, self.fosfatos_model.predict(absorbancia_fosfatos))
        conc_nitratos = np.maximum(0, self.nitratos_model.predict(absorbancia_nitratos))
        
        self.concentrations = {
            'Fosfatos': conc_fosfatos.flatten(),
            'Nitratos': conc_nitratos.flatten()
        }
        
        # Evaluar calidad del agua
        self.quality_scores = self.evaluate_water_quality(conc_fosfatos.flatten(), conc_nitratos.flatten())
        
        # Mostrar resultados
        self.display_results()
        
        # Actualizar gráficos
        self.update_graphs()
    
    def evaluate_water_quality(self, fosfatos, nitratos):
        # Basado en estándares de calidad de agua
        # Valores de referencia (mg/L):
        # Fosfatos: < 0.1 (bueno), 0.1-0.5 (moderado), >0.5 (malo)
        # Nitratos: < 10 (bueno), 10-50 (moderado), >50 (malo)
        
        scores = []
        
        for f, n in zip(fosfatos, nitratos):
            # Puntuación para fosfatos (máximo 50 puntos)
            if f <= 0.1:
                f_score = 50
            elif f <= 0.5:
                f_score = 50 - (f - 0.1) / 0.4 * 30  # Lineal de 50 a 20
            else:
                f_score = max(0, 20 - (f - 0.5) * 10)  # Penalización más severa
            
            # Puntuación para nitratos (máximo 50 puntos)
            if n <= 10:
                n_score = 50
            elif n <= 50:
                n_score = 50 - (n - 10) / 40 * 30  # Lineal de 50 a 20
            else:
                n_score = max(0, 20 - (n - 50) * 0.2)  # Penalización más suave
            
            # Puntuación total
            total_score = f_score + n_score
            scores.append(total_score)
        
        return scores
    
    def display_results(self):
        self.results_text.delete(1.0, tk.END)
        
        # Información de modelos
        self.results_text.insert(tk.END, "MODELOS DE REGRESIÓN\n")
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        self.results_text.insert(tk.END, "FOSFATOS:\n")
        self.results_text.insert(tk.END, f"Ecuación: y = {self.fosfatos_model.coef_[0]:.4f}x + {self.fosfatos_model.intercept_:.4f}\n")
        self.results_text.insert(tk.END, f"Coeficiente de determinación (R²): {self.fosfatos_model.score(np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1), self.input_data['Absorbancia Fosfatos']):.4f}\n\n")
        
        self.results_text.insert(tk.END, "NITRATOS:\n")
        self.results_text.insert(tk.END, f"Ecuación: y = {self.nitratos_model.coef_[0]:.4f}x + {self.nitratos_model.intercept_:.4f}\n")
        self.results_text.insert(tk.END, f"Coeficiente de determinación (R²): {self.nitratos_model.score(np.array(self.input_data['Concentración (mg/L)']).reshape(-1, 1), self.input_data['Absorbancia Nitratos']):.4f}\n\n")
        
        # Concentraciones estimadas
        self.results_text.insert(tk.END, "CONCENTRACIONES ESTIMADAS EN EFLUENTES\n")
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        for i, muestra in enumerate(self.output_data['Muestra']):
            self.results_text.insert(tk.END, f"{muestra}:\n")
            self.results_text.insert(tk.END, f"  Fosfatos: {self.concentrations['Fosfatos'][i]:.4f} mg/L\n")
            self.results_text.insert(tk.END, f"  Nitratos: {self.concentrations['Nitratos'][i]:.4f} mg/L\n")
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
        
        # Evaluación general
        promedio = np.mean(self.quality_scores)
        if promedio >= 70:
            evaluacion_general = "BUENA CALIDAD"
        elif promedio >= 50:
            evaluacion_general = "CALIDAD MODERADA - Se recomienda monitoreo continuo"
        else:
            evaluacion_general = "MALA CALIDAD - Se requieren medidas correctivas"
        
        self.results_text.insert(tk.END, f"\nEVALUACIÓN GENERAL: {evaluacion_general}\n")
    
    def update_graphs(self):
        # Actualizar gráficos
        self.calibration_canvas.get_tk_widget().destroy()
        self.concentration_canvas.get_tk_widget().destroy()
        self.quality_canvas.get_tk_widget().destroy()
        
        # Recrear gráficos
        calibration_frame = self.calibration_canvas.get_tk_widget().master
        concentration_frame = self.concentration_canvas.get_tk_widget().master
        quality_frame = self.quality_canvas.get_tk_widget().master
        
        self.calibration_canvas = self.create_calibration_plot(calibration_frame)
        self.concentration_canvas = self.create_concentration_plot(concentration_frame)
        self.quality_canvas = self.create_quality_plot(quality_frame)
    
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
                
                # Aquí se procesaría el archivo cargado
                # Por simplicidad, no implementaremos la carga completa en este ejemplo
                messagebox.showinfo("Éxito", "Datos cargados correctamente")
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
                # Crear DataFrame con resultados
                resultados_df = pd.DataFrame({
                    'Muestra': self.output_data['Muestra'],
                    'Absorbancia Fosfatos': self.output_data['Absorbancia Fosfatos'],
                    'Absorbancia Nitratos': self.output_data['Absorbancia Nitratos'],
                    'Concentración Fosfatos (mg/L)': self.concentrations['Fosfatos'],
                    'Concentración Nitratos (mg/L)': self.concentrations['Nitratos'],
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
                
                efluentes_data = [['Muestra', 'Fosfatos (mg/L)', 'Nitratos (mg/L)', 'Puntuación', 'Evaluación']]
                
                for i, muestra in enumerate(self.output_data['Muestra']):
                    evaluacion = 'BUENA' if self.quality_scores[i] >= 70 else 'MODERADA' if self.quality_scores[i] >= 50 else 'MALA'
                    efluentes_data.append([
                        muestra,
                        f"{self.concentrations['Fosfatos'][i]:.4f}",
                        f"{self.concentrations['Nitratos'][i]:.4f}",
                        f"{self.quality_scores[i]:.1f}",
                        evaluacion
                    ])
                
                efluentes_table = Table(efluentes_data)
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
                    ['Parámetro', 'Fosfatos (mg/L)', 'Nitratos (mg/L)', 'Calidad (puntos)'],
                    ['Mínimo', f"{np.min(self.concentrations['Fosfatos']):.4f}", 
                              f"{np.min(self.concentrations['Nitratos']):.4f}", 
                              f"{np.min(self.quality_scores):.1f}"],
                    ['Máximo', f"{np.max(self.concentrations['Fosfatos']):.4f}", 
                              f"{np.max(self.concentrations['Nitratos']):.4f}", 
                              f"{np.max(self.quality_scores):.1f}"],
                    ['Promedio', f"{np.mean(self.concentrations['Fosfatos']):.4f}", 
                                f"{np.mean(self.concentrations['Nitratos']):.4f}", 
                                f"{np.mean(self.quality_scores):.1f}"],
                    ['Desviación Estándar', f"{np.std(self.concentrations['Fosfatos']):.4f}", 
                                          f"{np.std(self.concentrations['Nitratos']):.4f}", 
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
                
                # Evaluación general
                promedio = np.mean(self.quality_scores)
                if promedio >= 70:
                    evaluacion_general = "BUENA CALIDAD - El agua cumple con los estándares de calidad"
                elif promedio >= 50:
                    evaluacion_general = "CALIDAD MODERADA - Se recomienda monitoreo continuo y considerar medidas preventivas"
                else:
                    evaluacion_general = "MALA CALIDAD - Se requieren medidas correctivas inmediatas para mejorar la calidad del agua"
                
                story.append(Paragraph("Evaluación General", styles['Heading2']))
                story.append(Spacer(1, 6))
                story.append(Paragraph(evaluacion_general, styles['Normal']))
                
                # Generar PDF
                doc.build(story)
                messagebox.showinfo("Éxito", "Reporte PDF generado correctamente")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo generar el reporte PDF: {str(e)}")
    
    def generate_quality_report(self):
        # Función para generar reporte de calidad en el área de texto
        self.report_text.delete(1.0, tk.END)
        
        self.report_text.insert(tk.END, "REPORTE DE CALIDAD DEL AGUA - PETAR\n")
        self.report_text.insert(tk.END, "="*60 + "\n\n")
        
        # Evaluación general
        promedio = np.mean(self.quality_scores)
        
        self.report_text.insert(tk.END, "EVALUACIÓN GENERAL\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        if promedio >= 70:
            self.report_text.insert(tk.END, "✓ CALIDAD BUENA\n")
            self.report_text.insert(tk.END, "  El agua cumple con los estándares de calidad establecidos.\n")
            self.report_text.insert(tk.END, "  No se requieren acciones correctivas inmediatas.\n\n")
        elif promedio >= 50:
            self.report_text.insert(tk.END, "⚠ CALIDAD MODERADA\n")
            self.report_text.insert(tk.END, "  El agua muestra signos de contaminación moderada.\n")
            self.report_text.insert(tk.END, "  Se recomienda:\n")
            self.report_text.insert(tk.END, "  - Monitoreo continuo de los parámetros\n")
            self.report_text.insert(tk.END, "  - Identificación de fuentes de contaminación\n")
            self.report_text.insert(tk.END, "  - Implementación de medidas preventivas\n\n")
        else:
            self.report_text.insert(tk.END, "✗ CALIDAD MALA\n")
            self.report_text.insert(tk.END, "  El agua presenta niveles de contaminación preocupantes.\n")
            self.report_text.insert(tk.END, "  Se requieren acciones inmediatas:\n")
            self.report_text.insert(tk.END, "  - Investigación de fuentes de contaminación\n")
            self.report_text.insert(tk.END, "  - Implementación de tratamientos correctivos\n")
            self.report_text.insert(tk.END, "  - Notificación a autoridades competentes\n\n")
        
        # Análisis por parámetro
        self.report_text.insert(tk.END, "ANÁLISIS POR PARÁMETRO\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        # Fosfatos
        avg_fosfatos = np.mean(self.concentrations['Fosfatos'])
        self.report_text.insert(tk.END, "FOSFATOS:\n")
        self.report_text.insert(tk.END, f"  Concentración promedio: {avg_fosfatos:.4f} mg/L\n")
        
        if avg_fosfatos <= 0.1:
            self.report_text.insert(tk.END, "  ✓ Nivel dentro de lo aceptable (< 0.1 mg/L)\n")
        elif avg_fosfatos <= 0.5:
            self.report_text.insert(tk.END, "  ⚠ Nivel moderado (0.1 - 0.5 mg/L)\n")
            self.report_text.insert(tk.END, "    Posible fuente: Fertilizantes, detergentes\n")
        else:
            self.report_text.insert(tk.END, "  ✗ Nivel elevado (> 0.5 mg/L)\n")
            self.report_text.insert(tk.END, "    Fuente probable: Contaminación agrícola o industrial\n")
        
        # Nitratos
        avg_nitratos = np.mean(self.concentrations['Nitratos'])
        self.report_text.insert(tk.END, "NITRATOS:\n")
        self.report_text.insert(tk.END, f"  Concentración promedio: {avg_nitratos:.4f} mg/L\n")
        
        if avg_nitratos <= 10:
            self.report_text.insert(tk.END, "  ✓ Nivel dentro de lo aceptable (< 10 mg/L)\n")
        elif avg_nitratos <= 50:
            self.report_text.insert(tk.END, "  ⚠ Nivel moderado (10 - 50 mg/L)\n")
            self.report_text.insert(tk.END, "    Posible fuente: Fertilizantes, aguas residuales\n")
        else:
            self.report_text.insert(tk.END, "  ✗ Nivel elevado (> 50 mg/L)\n")
            self.report_text.insert(tk.END, "    Fuente probable: Contaminación por aguas residuales\n")
        
        # Recomendaciones
        self.report_text.insert(tk.END, "\nRECOMENDACIONES\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        if promedio >= 70:
            self.report_text.insert(tk.END, "• Continuar con el monitoreo rutinario\n")
            self.report_text.insert(tk.END, "• Mantener los protocolos actuales de tratamiento\n")
        elif promedio >= 50:
            self.report_text.insert(tk.END, "• Incrementar frecuencia de monitoreo\n")
            self.report_text.insert(tk.END, "• Identificar y controlar fuentes de contaminación\n")
            self.report_text.insert(tk.END, "• Revisar eficiencia del sistema de tratamiento\n")
            self.report_text.insert(tk.END, "• Considerar implementación de tratamientos adicionales\n")
        else:
            self.report_text.insert(tk.END, "• Realizar investigación inmediata de fuentes de contaminación\n")
            self.report_text.insert(tk.END, "• Implementar medidas correctivas urgentes\n")
            self.report_text.insert(tk.END, "• Notificar a autoridades ambientales\n")
            self.report_text.insert(tk.END, "• Considerar suspensión temporal de operaciones si es necesario\n")
            self.report_text.insert(tk.END, "• Evaluar sistema de tratamiento actual\n")
        
        # Próximos pasos
        self.report_text.insert(tk.END, "\nPRÓXIMOS PASOS\n")
        self.report_text.insert(tk.END, "-"*40 + "\n")
        
        self.report_text.insert(tk.END, "1. Revisar resultados con el equipo técnico\n")
        self.report_text.insert(tk.END, "2. Elaborar plan de acción basado en las recomendaciones\n")
        self.report_text.insert(tk.END, "3. Programar próxima ronda de muestreo y análisis\n")
        self.report_text.insert(tk.END, "4. Documentar todas las acciones realizadas\n")
        
        self.report_text.insert(tk.END, f"\nReporte generado el: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")

def main():
    root = tk.Tk()
    app = WaterQualityAnalyzer(root)
    root.mainloop()

if __name__ == "__main__":
    main()