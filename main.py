from controller.man_hour_controller import ManHourController
from models.man_hour_model import ManHourModel
from view.man_hour_view import ManHourView

if __name__ == "__main__":
    input_file = "Month's_leave_8.xlsx"
    output_file = "output_file.xlsx"

    model = ManHourModel(input_file)
    view = ManHourView()
    controller = ManHourController(model, view)

    controller.process_man_hours(output_file)
