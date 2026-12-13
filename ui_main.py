import math
from queue import Empty, Queue
from threading import Thread

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from data_manager import DATA_PATH, DataManager
from model_manager import MODEL_PATH, PRIMARY_MODEL, ModelManager


BACKGROUND = '#f4f5f2'
SIDEBAR = '#252826'
SIDEBAR_TEXT = '#ecefea'
SIDEBAR_MUTED = '#aeb8b1'
SIDEBAR_ACTIVE = '#394841'
PANEL = '#ffffff'
BORDER = '#dce2db'
TEXT = '#222b26'
MUTED = '#52625a'
TEAL = '#236a57'
TEAL_HOVER = '#195340'
MINT = '#e4f2e8'
RED = '#9d3537'
BLUSH = '#fae9e5'
GOLD = '#80591f'
SAND = '#f8efdc'
BLUE = '#435f91'
ICE = '#eaf0fa'


def label(parent, text, size=14, color=TEXT, bold=False, **kwargs):
    font = ctk.CTkFont(family='Segoe UI', size=size, weight='bold' if bold else 'normal')
    return ctk.CTkLabel(parent, text=text, font=font, text_color=color, **kwargs)


def panel(parent):
    return ctk.CTkFrame(parent, fg_color=PANEL, border_color=BORDER, border_width=1, corner_radius=16)


class FraudDetectionApp(ctk.CTk):
    def __init__(self, model_path=MODEL_PATH, data_path=DATA_PATH):
        ctk.set_appearance_mode('light')
        super().__init__(fg_color=BACKGROUND)
        self.title('Sentinel AI | Transaction Fraud Analysis')
        self.geometry('1180x810')
        self.minsize(900, 620)
        self.data_path = data_path
        self.data_manager = DataManager()
        self.model_manager = ModelManager(model_path)
        self.data_manager.preprocessor = self.model_manager.preprocessor
        self.events = Queue()
        self.last_processed_data = None
        self.frames = {}
        self.nav_buttons = {}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.create_sidebar()
        self.create_dashboard_frame()
        self.create_analysis_frame()
        self.create_prediction_frame()
        self.refresh_model_state()
        self.show_frame('Dashboard')

        if self.model_manager.trained:
            self.log('Restored the saved classifiers and fitted preprocessor.')
            self.render_analytics()
        else:
            self.log(self.model_manager.load_error or 'Train classifiers to start analyzing transactions.')

    def create_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=190, corner_radius=0, fg_color=SIDEBAR)
        sidebar.grid(row=0, column=0, sticky='ns')
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(5, weight=1)
        brand = ctk.CTkFrame(sidebar, fg_color='transparent')
        brand.grid(row=0, sticky='w', padx=15, pady=(25, 5))
        label(brand, 'S', 18, SIDEBAR, True, width=30, height=30,
              fg_color='#a9dfca', corner_radius=9).pack(side='left', padx=(0, 9))
        label(brand, 'Sentinel AI', 19, SIDEBAR_TEXT, True).pack(side='left')
        label(sidebar, 'Transaction fraud analysis', 12, SIDEBAR_MUTED).grid(row=1, sticky='w', padx=17, pady=(0, 23))
        for row, (key, title) in enumerate(
            [('Dashboard', 'Dashboard'), ('Analysis', 'Model analytics'), ('Prediction', 'Check transaction')], start=2
        ):
            button = ctk.CTkButton(
                sidebar, text=title, anchor='w', height=42, corner_radius=9,
                fg_color='transparent', hover_color=SIDEBAR_ACTIVE, text_color=SIDEBAR_TEXT,
                border_spacing=12, font=ctk.CTkFont(family='Segoe UI', size=13, weight='bold'),
                command=lambda name=key: self.show_frame(name),
            )
            button.grid(row=row, column=0, sticky='ew', padx=12, pady=4)
            self.nav_buttons[key] = button
        self.status_label = label(sidebar, '', 12, SIDEBAR_MUTED, True,
                                  fg_color=SIDEBAR_ACTIVE, corner_radius=9, height=34)
        self.status_label.grid(row=6, column=0, sticky='ew', padx=12, pady=20)

    def create_page(self, name, title, subtitle):
        frame = ctk.CTkScrollableFrame(self, fg_color=BACKGROUND, corner_radius=0,
                                       scrollbar_button_color='#c2cec4', scrollbar_button_hover_color='#9faea2')
        self.frames[name] = frame
        label(frame, title, 36, bold=True).pack(anchor='w', padx=25, pady=(20, 0))
        label(frame, subtitle, 14, MUTED).pack(anchor='w', padx=26, pady=(0, 16))
        return frame

    def create_dashboard_frame(self):
        frame = self.create_page('Dashboard', 'Dashboard', 'Monitor classifier performance and manage training.')
        metrics = ctk.CTkFrame(frame, fg_color='transparent')
        metrics.pack(fill='x', padx=25, pady=(0, 14))
        metrics.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform='summary')
        self.summary_values = {}
        for column, (key, title, detail, color, background) in enumerate([
            ('models', 'Trained models', 'Available for comparison', TEAL, MINT),
            ('holdout', 'Holdout transactions', 'Shared evaluation split', BLUE, ICE),
            ('recall', 'Fraud recall', 'Random Forest', GOLD, SAND),
            ('alerts', 'False alerts', 'Random Forest', RED, BLUSH),
        ]):
            card = ctk.CTkFrame(metrics, fg_color=background, corner_radius=15)
            card.grid(row=0, column=column, padx=(0, 9) if column < 3 else 0, sticky='nsew')
            label(card, title, 12, color, True).pack(anchor='w', padx=13, pady=(10, 0))
            value = label(card, '—', 29, bold=True)
            value.pack(anchor='w', padx=13)
            self.summary_values[key] = value
            label(card, detail, 11, MUTED).pack(anchor='w', padx=13, pady=(0, 9))

        overview = ctk.CTkFrame(frame, fg_color='transparent')
        overview.pack(fill='x', padx=25, pady=(0, 14))
        overview.grid_columnconfigure((0, 1), weight=1, uniform='overview')
        chart_card = panel(overview)
        chart_card.grid(row=0, column=0, padx=(0, 7), sticky='nsew')
        label(chart_card, 'Fraud F1 by model', 18, bold=True).pack(anchor='w', padx=15, pady=(9, 0))
        figure = Figure(figsize=(3.4, 1.75), dpi=100, facecolor=PANEL, layout='constrained')
        self.overview_axis = figure.add_subplot()
        self.overview_canvas = FigureCanvasTkAgg(figure, master=chart_card)
        self.overview_canvas.get_tk_widget().pack(fill='x', padx=10, pady=(2, 8))

        scores = panel(overview)
        scores.grid(row=0, column=1, padx=(7, 0), sticky='nsew')
        heading = ctk.CTkFrame(scores, fg_color='transparent')
        heading.pack(fill='x', padx=15, pady=(9, 5))
        label(heading, 'Fraud detection', 18, bold=True).pack(side='left')
        ctk.CTkButton(heading, text='Full analytics', width=80, height=26, fg_color=MINT,
                      hover_color='#cfe6d8', text_color=TEAL,
                      command=lambda: self.show_frame('Analysis')).pack(side='right')
        self.dashboard_scores = ctk.CTkFrame(scores, fg_color='transparent')
        self.dashboard_scores.pack(fill='x', padx=15, pady=(0, 8))

        training = ctk.CTkFrame(frame, fg_color='transparent')
        training.pack(fill='x', padx=25, pady=(0, 20))
        training.grid_columnconfigure((0, 1), weight=1, uniform='training')
        card = panel(training)
        card.grid(row=0, column=0, padx=(0, 7), sticky='nsew')
        label(card, 'Classifier training', 18, bold=True).pack(anchor='w', padx=16, pady=(9, 0))
        self.source_label = label(card, '', 14, MUTED)
        self.source_label.pack(anchor='w', padx=16, pady=(0, 8))
        self.progress = ctk.CTkProgressBar(card, height=7, fg_color=MINT, progress_color=TEAL)
        self.progress.pack(fill='x', padx=16)
        self.progress.set(0)
        self.stage_label = label(card, 'Ready to train', 13, MUTED)
        self.stage_label.pack(anchor='w', padx=16, pady=(2, 6))
        self.train_btn = ctk.CTkButton(
            card, text='Train five models', command=self.start_training_thread,
            height=34, fg_color=TEAL, hover_color=TEAL_HOVER, text_color='white',
        )
        self.train_btn.pack(anchor='w', padx=16, pady=(0, 12))

        activity = panel(training)
        activity.grid(row=0, column=1, padx=(7, 0), sticky='nsew')
        label(activity, 'Training activity', 18, bold=True).pack(anchor='w', padx=16, pady=(9, 2))
        self.log_textbox = ctk.CTkTextbox(
            activity, height=106, fg_color=BACKGROUND, text_color=TEXT, wrap='word',
            font=ctk.CTkFont(family='Consolas', size=12), state='disabled',
        )
        self.log_textbox.pack(fill='x', padx=16, pady=(0, 12))

    def render_dashboard_results(self):
        manager = self.model_manager
        primary = manager.results.get(PRIMARY_MODEL)
        values = {
            'models': f'{len(manager.results)} / {len(manager.models)}',
            'holdout': f'{manager.holdout_size:,}' if primary else '—',
            'recall': f"{primary['Recall']:.1%}" if primary else '—',
            'alerts': f"{primary['Confusion Matrix'][0, 1]:,}" if primary else '—',
        }
        for key, value in values.items():
            self.summary_values[key].configure(text=value)

        axis = self.overview_axis
        axis.clear()
        axis.set_facecolor(PANEL)
        scores = self.dashboard_scores
        for child in scores.winfo_children():
            child.destroy()
        if not manager.results:
            axis.set_axis_off()
            axis.text(0.5, 0.5, 'Train the models to see their scores.', ha='center', va='center', color=MUTED)
            label(scores, 'No evaluation results yet.', 13, MUTED).pack(anchor='w', pady=10)
        else:
            axis.set_axis_on()
            names = ['Neural network' if name.startswith('ANN') else name for name in manager.results]
            chart_names = ['Naive Bayes' if name == 'Gaussian Naive Bayes' else name for name in names]
            f1 = [values['F1-Score'] for values in manager.results.values()]
            axis.barh(chart_names[::-1], f1[::-1], color=[TEAL if name == PRIMARY_MODEL else '#cd8678'
                                                         for name in names[::-1]], height=0.58)
            axis.set_xlim(0, 1)
            axis.set_xticks([0, 0.5, 1], ['0%', '50%', '100%'])
            axis.set_axisbelow(True)
            axis.grid(axis='x', color=BORDER, linewidth=0.8)
            axis.tick_params(length=0, labelsize=8, colors=MUTED)
            for spine in axis.spines.values():
                spine.set_visible(False)
            scores.grid_columnconfigure(0, weight=1)
            for column, title in enumerate(('Classifier', 'Recall', 'False alerts')):
                label(scores, title, 11, MUTED, True).grid(row=0, column=column, padx=4, sticky='w' if column == 0 else 'e')
            for row, (name, metrics) in enumerate(zip(names, manager.results.values()), start=1):
                color = TEAL if name == PRIMARY_MODEL else TEXT
                for column, value in enumerate((name, f"{metrics['Recall']:.1%}",
                                                f"{metrics['Confusion Matrix'][0, 1]:,}")):
                    label(scores, value, 12, color, name == PRIMARY_MODEL).grid(
                        row=row, column=column, padx=4, sticky='w' if column == 0 else 'e')
        self.overview_canvas.draw_idle()

    def create_analysis_frame(self):
        frame = self.create_page('Analysis', 'Model analytics', 'Compare the classifiers on the same holdout transactions.')
        self.analysis_container = ctk.CTkFrame(frame, fg_color='transparent')
        self.analysis_container.pack(fill='x', padx=26, pady=(0, 24))
        label(self.analysis_container, 'Train the classifiers to view holdout results.', 14, MUTED).pack(anchor='w')

    def create_prediction_frame(self):
        frame = self.create_page('Prediction', 'Check transaction', 'Enter the transaction amount and balances to review the fraud flags.')
        columns = ctk.CTkFrame(frame, fg_color='transparent')
        columns.pack(fill='x', padx=25, pady=(0, 20))
        columns.grid_columnconfigure((0, 1), weight=1, uniform='transaction')
        form = panel(columns)
        form.grid(row=0, column=0, sticky='nsew', padx=(0, 7))
        form.grid_columnconfigure((0, 1), weight=1, uniform='fields')
        label(form, 'Transaction details', 19, bold=True).grid(row=0, column=0, columnspan=2, sticky='w', padx=15, pady=(12, 4))
        self.entries = {}
        variables = []
        fields = [
            ('Hour / step', 'step'), ('Amount', 'amount'),
            ('Sender balance before', 'oldbalanceOrg'), ('Sender balance after', 'newbalanceOrig'),
            ('Recipient balance before', 'oldbalanceDest'), ('Recipient balance after', 'newbalanceDest'),
        ]
        for index, (caption, key) in enumerate(fields):
            row, column = divmod(index, 2)
            label(form, caption, 12, MUTED).grid(row=row * 2 + 1, column=column, sticky='w', padx=12, pady=(4, 0))
            variable = ctk.StringVar(master=self)
            variables.append(variable)
            entry = ctk.CTkEntry(form, textvariable=variable, height=34, border_color=BORDER, fg_color=BACKGROUND,
                                 text_color=TEXT, placeholder_text_color=MUTED, placeholder_text='0' if key == 'step' else '0.00')
            entry.grid(row=row * 2 + 2, column=column, sticky='ew', padx=12, pady=(0, 3))
            self.entries[key] = entry
        label(form, 'Transaction type', 12, MUTED).grid(row=7, column=0, columnspan=2, sticky='w', padx=12, pady=(5, 0))
        transaction_type = ctk.StringVar(master=self, value='TRANSFER')
        variables.append(transaction_type)
        self.type_combo = ctk.CTkComboBox(
            form, values=['CASH_OUT', 'TRANSFER', 'PAYMENT', 'CASH_IN', 'DEBIT'],
            variable=transaction_type,
            state='readonly', fg_color=BACKGROUND, border_color=BORDER, height=34, text_color=TEXT,
            button_color=MINT, button_hover_color='#cfe6d8', dropdown_fg_color=PANEL,
        )
        self.type_combo.grid(row=8, column=0, columnspan=2, sticky='ew', padx=12, pady=(0, 12))
        self.btn_run_pred = ctk.CTkButton(
            form, text='Analyze transaction', command=self.run_prediction, state='disabled',
            fg_color=TEAL, hover_color=TEAL_HOVER, text_color='white', height=37,
        )
        self.btn_run_pred.grid(row=9, column=0, columnspan=2, sticky='ew', padx=12, pady=(0, 14))
        self.input_feedback = label(form, '', 12, RED, wraplength=265, justify='left')
        self.input_feedback.grid(row=10, column=0, columnspan=2, sticky='w', padx=12, pady=(0, 10))
        self.input_feedback.grid_remove()

        result = panel(columns)
        result.grid(row=0, column=1, sticky='nsew', padx=(7, 0))
        label(result, 'Transaction verdict', 19, bold=True).pack(anchor='w', padx=15, pady=(12, 6))
        self.result_lbl = label(result, 'Awaiting transaction', 18, bold=True, height=37,
                                anchor='w', padx=12, fg_color=BACKGROUND, corner_radius=9)
        self.result_lbl.pack(fill='x', padx=15)
        self.flag_details = label(result, '', 12, MUTED, wraplength=269, justify='left')
        self.flag_details.pack(anchor='w', padx=15, pady=(3, 4))
        self.balance_details = label(result, '', 12, GOLD, wraplength=269, justify='left', anchor='w')
        self.prediction_rows = ctk.CTkFrame(result, fg_color='transparent')
        self.prediction_rows.pack(fill='x', padx=15)
        self.prediction_rows.grid_columnconfigure(0, weight=1)
        self.btn_explain = ctk.CTkButton(
            result, text='Explain logistic regression', command=self.explain_prediction,
            state='disabled', fg_color=MINT, hover_color='#cfe6d8', text_color=TEAL,
        )
        self.btn_explain.pack(anchor='w', padx=15, pady=(9, 14))
        for variable in variables:
            variable.trace_add('write', self.clear_edited_prediction)

    def show_frame(self, name):
        for key, frame in self.frames.items():
            frame.grid_remove()
            self.nav_buttons[key].configure(fg_color=SIDEBAR_ACTIVE if key == name else 'transparent',
                                            text_color='#c6efdf' if key == name else SIDEBAR_TEXT)
        self.frames[name].grid(row=0, column=1, sticky='nsew')

    def log(self, message):
        self.log_textbox.configure(state='normal')
        self.log_textbox.insert('end', message + '\n')
        self.log_textbox.see('end')
        self.log_textbox.configure(state='disabled')

    def refresh_model_state(self):
        ready = self.model_manager.trained
        self.status_label.configure(text='Models ready' if ready else 'Training required',
                                    text_color='#b5e8d2' if ready else SIDEBAR_MUTED)
        self.source_label.configure(text=self.model_manager.source_description or 'Uses local transaction data when available.')
        self.stage_label.configure(text='Training complete' if ready else 'Ready to train')
        self.progress.set(1 if ready else 0)
        self.train_btn.configure(text='Retrain models' if ready else 'Train five models', state='normal')
        self.btn_run_pred.configure(state='normal' if ready else 'disabled')
        self.btn_explain.configure(state='normal' if ready and self.last_processed_data is not None else 'disabled')
        self.render_dashboard_results()

    def start_training_thread(self):
        self.progress.set(0)
        self.stage_label.configure(text='Starting training')
        self.status_label.configure(text='Training models', text_color='#b5e8d2')
        self.train_btn.configure(state='disabled', text='Training in progress')
        self.btn_run_pred.configure(state='disabled')
        self.btn_explain.configure(state='disabled')
        Thread(target=self.run_training, daemon=True).start()
        self.after(75, self.poll_training)

    def run_training(self):
        try:
            manager = ModelManager(self.model_manager.model_path, load_existing=False)
            data = DataManager()
            manager.train(data, self.data_path, report=lambda message, progress: self.events.put(('progress', message, progress)))
            self.events.put(('ready', manager, data))
        except Exception as exc:
            self.events.put(('error', str(exc), None))

    def poll_training(self):
        while True:
            try:
                event, first, second = self.events.get_nowait()
            except Empty:
                self.after(75, self.poll_training)
                return
            if event == 'progress':
                self.log(first)
                self.stage_label.configure(text=first)
                self.progress.set(second)
            elif event == 'error':
                self.refresh_model_state()
                self.stage_label.configure(text='Training failed. See activity for details.')
                self.log(f'Training failed: {first}')
                return
            else:
                self.model_manager, self.data_manager = first, second
                self.reset_prediction()
                self.refresh_model_state()
                self.log('Training complete. Holdout results are available in Model analytics.')
                self.render_analytics()
                return

    def render_analytics(self):
        parent = self.analysis_container
        for child in parent.winfo_children():
            child.destroy()
        manager = self.model_manager
        results = manager.results
        combined = manager.vote_results
        label(parent, f'{manager.source_description}  |  Holdout: {manager.holdout_size:,} transactions, '
              f'{manager.holdout_fraud:,} labeled fraud', 13, MUTED).pack(anchor='w', pady=(0, 8))

        table = panel(parent)
        table.pack(fill='x', pady=(0, 12))
        metrics = ('Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Average Precision')
        table.grid_columnconfigure(0, weight=3)
        for column, name in enumerate(('Classifier', *metrics)):
            if column > 0:
                table.grid_columnconfigure(column, weight=1, uniform='metrics')
            heading = 'Avg. precision' if name == 'Average Precision' else name
            label(table, heading, 12, MUTED, True).grid(row=0, column=column, padx=5, pady=(10, 4), sticky='w' if column == 0 else '')
        comparison = 'Any-model comparison'
        for row, (name, scores) in enumerate([*results.items(), (comparison, combined)], start=1):
            primary = name == PRIMARY_MODEL
            color = TEAL if primary else TEXT
            label(table, name, 13, color, primary).grid(row=row, column=0, padx=8, pady=(0, 5), sticky='w')
            for column, metric in enumerate(metrics, start=1):
                if metric in ('AUC', 'Average Precision'):
                    value = f'{scores[metric]:.5f}' if metric in scores else '—'
                else:
                    digits = 3 if metric == 'Accuracy' else 2
                    value = f'{scores[metric]:.{digits}%}'
                label(table, value, 13, color).grid(row=row, column=column, padx=4, pady=(0, 5))

        label(parent, f'{PRIMARY_MODEL} determines the transaction verdict.', 13, MUTED).pack(anchor='w', pady=(0, 8))
        self.render_charts(parent, {**results, comparison: combined})

    def render_charts(self, parent, results):
        figure = Figure(figsize=(8, 8.4), dpi=95, facecolor=PANEL, layout='constrained')
        grid = figure.add_gridspec(3, 3, height_ratios=[1.6, 1, 1])
        roc = figure.add_subplot(grid[0, :])
        for name, scores in results.items():
            if 'AUC' in scores:
                roc.plot(scores['FPR'], scores['TPR'], label=f"{name} ({scores['AUC']:.5f})")
        roc.plot([0, 1], [0, 1], '--', color=MUTED, alpha=0.45)
        roc.set(title='ROC curves', xlabel='False positive rate', ylabel='True positive rate')
        roc.legend(loc='lower right', fontsize=8, facecolor=PANEL, labelcolor=TEXT, edgecolor=BORDER)
        for index, (name, scores) in enumerate(results.items()):
            row, column = divmod(index, 3)
            axis = figure.add_subplot(grid[row + 1, column])
            matrix = scores['Confusion Matrix']
            axis.imshow(matrix, cmap='Greens', aspect='auto')
            for (y, x), value in np.ndenumerate(matrix):
                color = 'white' if value > matrix.max() * 0.62 else TEXT
                axis.text(x, y, f'{value:,}', ha='center', va='center', color=color, fontsize=9)
            axis.set(
                title=name, xlabel='Predicted', ylabel='Actual' if column == 0 else '',
                xticks=[0, 1], yticks=[0, 1], xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'],
            )
        for axis in figure.axes:
            axis.set_facecolor(BACKGROUND)
            axis.tick_params(colors=MUTED, labelsize=8)
            axis.title.set_color(TEXT)
            axis.title.set_fontsize(10)
            axis.xaxis.label.set_color(MUTED)
            axis.yaxis.label.set_color(MUTED)
            for spine in axis.spines.values():
                spine.set_color(BORDER)
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='x')

    def reset_prediction(self):
        self.last_processed_data = None
        self.result_lbl.configure(text='Awaiting transaction', text_color=TEXT, fg_color=BACKGROUND)
        self.flag_details.configure(text='')
        self.balance_details.pack_forget()
        self.input_feedback.grid_remove()
        self.btn_explain.configure(state='disabled')
        for widget in self.prediction_rows.winfo_children():
            widget.destroy()

    def clear_edited_prediction(self, *_):
        if self.last_processed_data is not None:
            self.reset_prediction()
            self.result_lbl.configure(text='Inputs changed. Analyze again.')

    def show_input_error(self, message):
        self.input_feedback.configure(text=message)
        self.input_feedback.grid()

    def run_prediction(self):
        self.reset_prediction()
        try:
            transaction = {name: float(entry.get()) for name, entry in self.entries.items()}
            if not all(math.isfinite(value) for value in transaction.values()):
                raise ValueError
        except ValueError:
            self.show_input_error('Enter a finite number in each transaction field.')
            return
        transaction['type'] = self.type_combo.get()
        try:
            processed = self.data_manager.process_input(transaction)
            predictions = self.model_manager.predict(processed)
        except ValueError as exc:
            self.show_input_error(str(exc))
            return
        primary_flag = predictions[PRIMARY_MODEL]['prediction'] == 1
        other_flags = [name for name, result in predictions.items()
                       if name != PRIMARY_MODEL and result['prediction'] == 1]
        balance_warnings = self.data_manager.balance_warnings(transaction)
        if primary_flag:
            title, color, background = 'Flagged for review', RED, BLUSH
        elif balance_warnings:
            title, color, background = 'Review balance mismatch', GOLD, SAND
        else:
            title, color, background = 'No fraud flag', TEAL, MINT
        self.result_lbl.configure(text=title, text_color=color, fg_color=background)
        summary = (f'{PRIMARY_MODEL} flagged this transaction.' if primary_flag
                   else f'{PRIMARY_MODEL} did not flag this transaction.')
        if other_flags:
            summary += f" Other models flagged it: {', '.join(other_flags)}."
        self.flag_details.configure(text=summary)
        if balance_warnings:
            self.balance_details.configure(text='\n'.join(balance_warnings))
            self.balance_details.pack(before=self.prediction_rows, anchor='w', padx=15, pady=(0, 5))
        for row, (name, result) in enumerate(predictions.items()):
            flagged = result['prediction'] == 1
            label(self.prediction_rows, name, 12, bold=name == PRIMARY_MODEL).grid(row=row, column=0, sticky='w', padx=(0, 6))
            verdict = 'Flagged' if flagged else 'No flag'
            label(self.prediction_rows, verdict, 12, RED if flagged else TEAL).grid(row=row, column=1, sticky='w', padx=(0, 6))
            label(self.prediction_rows, f"{result['probability']:.1%} fraud", 11, MUTED).grid(row=row, column=2, sticky='e')
        self.last_processed_data = processed
        self.btn_explain.configure(state='normal')

    def explain_prediction(self):
        if self.last_processed_data is None:
            return
        try:
            figure = self.model_manager.get_explanation(self.last_processed_data)
        except Exception as exc:
            self.show_input_error(f'Explanation unavailable. {exc}')
            return
        popup = ctk.CTkToplevel(self, fg_color=PANEL)
        popup.title('Logistic regression explanation')
        popup.geometry('890x620')
        label(popup, 'Red increases fraud log-odds. Blue decreases them.', 14, MUTED).pack(pady=10)
        canvas = FigureCanvasTkAgg(figure, master=popup)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True, padx=14, pady=(0, 14))
        popup.lift()
