class ManHourController:
    def __init__(self, model, view):
        self.model = model
        self.view = view

    def process_man_hours(self, output_file):
        daily_df, summary = self.model.process_data()
        self.view.show_summary(summary)
        self.view.save_to_excel(daily_df, summary, output_file)
