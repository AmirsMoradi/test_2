from controller.man_hour_gui_controller import ManHourGUIController
from view.man_hour_gui import ManHourGUI


if __name__ == "__main__":
    controller = ManHourGUIController()
    gui = ManHourGUI(controller)
    controller.set_gui(gui)
    gui.mainloop()
