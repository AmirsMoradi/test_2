import pandas as pd

class ManHourView:
    def show_summary(self, summary):
        for k, v in summary.items():
            print(f"{k}: {v}")

    def save_to_excel(self, daily_df, summary, output_file):
        summary_df = pd.DataFrame([summary])

        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            daily_df.to_excel(writer, index=False, sheet_name="DailyReport")
            summary_df.to_excel(writer, index=False, sheet_name="Summary")
