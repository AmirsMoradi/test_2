from models.man_hour_model import ManHourModel
from view.man_hour_view import ManHourView
from tkinter import filedialog


class ManHourGUIController:
    def __init__(self, gui):
        self.gui = gui
        self.view = ManHourView()
        self.input_file = None

    def select_file(self):
        self.input_file = filedialog.askopenfilename(
            filetypes=[("Excel Files", "*.xlsx")]
        )
        if self.input_file:
            self.gui.set_input_file(self.input_file)

    def run_calculation(self):
        if not self.input_file:
            self.gui.show_error("ابتدا فایل اکسل را انتخاب کنید")
            return

        inputs = self.gui.get_inputs()
        if not inputs:
            return

        output_file = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel Files", "*.xlsx")]
        )
        if not output_file:
            return

        model = ManHourModel(
            file_path=self.input_file,
            staff_count=inputs["staff_count"],
            real_production=inputs["real_production"],
            production_factor=inputs["production_factor"],
            factory_profit=inputs["factory_profit"]
        )

        daily_df, summary = model.process_data()
        self.view.save_to_excel(daily_df, summary, output_file)

        self.gui.show_message("فایل خروجی با موفقیت ایجاد شد")
