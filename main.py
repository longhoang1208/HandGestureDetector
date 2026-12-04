"""
=========================================================
HAND GESTURE DETECTOR
=========================================================
File name   : main.py
Description : The main source code of the software

---------------------------------------------------------
PROJECT STRUCTURE
---------------------------------------------------------
Project/
│
├── labels/
│   ├── asl_labels.json
│   ├── asl_labels_vi.json
│   └── medic_labels.json
│
├── models/
│   ├── asl_model.keras
│   └── medic_model.keras
│
├── modules/
│   ├── collect_data.py  ← Thu thập dữ liệu
│   ├── train_model.py   ← Huấn luyện mô hình
│   ├── single_sign.py   ← Nhận diện ký hiệu lẻ
│   └── multi_sign.py    ← Nhận diện chuỗi ký hiệu
│
├── Users/
│   ├── default_user/
│   │   ├── data/
│   │   │   ├── processed/        ← dataset directory
│   │   │   │   ├── Xin chào/     ← class name
│   │   │   │   │   ├── 0.npy     ← processed data
│   │   │   │   │   ├── 1.npy
│   │   │   │   │   └── ...
│   │   │   │   └── ...
│   │   │   │
│   │   │   └── training_plot/    ← training plots directory
│   │   │       ├── training_plot.png     ← accuracy, loss
│   │   │       └── confusion_matrix.png  ← confusion matrix
│   │   │
│   │   ├── labels/
│   │   │   ├── labels.json
│   │   │   └── ...
│   │   │
│   │   └── models/
│   │       ├── model.keras
│   │       └── ...
│   │    
│   └── <user_1>/
│       └── ...
│
├── utils/
│   ├── _config.py
│   ├── _detector.py
│   ├── _landmark.py
│   ├── _tts_module.py
│   └── init.py
│
├── voices/
│   ├── en_US-lessac-medium.onnx
│   └── en_US-lessac-medium.onnx.json
│
├── main.py
│
└── resources_rc.py
---------------------------------------------------------
"""


from modules.collect_data import CollectModule
from modules.train_model  import TrainingModule
from modules.single_sign  import Module1
from modules.multi_sign   import Module2

import resources_rc
import sys
import os
import gc
import shutil
from pathlib import Path
from utils._config import config

from PySide6.QtWidgets import QApplication
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtWidgets import QVBoxLayout
from PySide6.QtWidgets import QWidget
from PySide6.QtWidgets import QPushButton
from PySide6.QtWidgets import QStackedWidget
from PySide6.QtWidgets import QLabel
from PySide6.QtWidgets import QComboBox
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import QTreeView
from PySide6.QtWidgets import QLineEdit
from PySide6.QtWidgets import QFileSystemModel
from PySide6.QtWidgets import QSplitter
from PySide6.QtWidgets import QMainWindow

from PySide6.QtCore import QDir
from PySide6.QtCore import QFileSystemWatcher
from PySide6.QtGui  import QIcon
from PySide6.QtGui  import QPixmap
from PySide6.QtGui  import QFont

from PySide6.QtCore import Qt


CFG = config()


"""
-------------------------------------------------------------
SELECT USER PAGE
-------------------------------------------------------------
"""
class SelectUserPage(QMainWindow):
    def __init__(self):
        super().__init__()

        self.main_widget = QWidget()
        self.main_widget.setMinimumWidth(CFG.default_frame_size[0]//2)
        self.main_layout = QVBoxLayout(self.main_widget)

        self.user_list = QComboBox()
        self.user_list.setFont(QFont('Arial', 14))
        self.user_list.setFixedSize(CFG.inputSize[0], CFG.inputSize[1])
        self.user_list.setEditable(True)

        # Hiển thị danh sách 
        Path(CFG.users_dir).mkdir(parents=True, exist_ok=True)
        self.refresh_users()

        self.watcher = QFileSystemWatcher(self)
        self.watcher.addPath(CFG.users_dir)
        self.watcher.directoryChanged.connect(self.refresh_users)

        # Select user button
        self.select_btn = QPushButton("Select user name")
        self.select_btn.setMaximumWidth(CFG.button_width)

        # Create user button
        self.create_btn = QPushButton("New user")

        # Arrange layout
        self.main_layout.addStretch()
        self.main_layout.addWidget(self.user_list)
        self.main_layout.addWidget(self.select_btn)
        self.main_layout.addStretch()

        self.main_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.file_model = QFileSystemModel()
        self.file_model.setFilter(
            QDir.Filter.AllDirs |
            QDir.Filter.Files |
            QDir.Filter.NoDotAndDotDot
        )
        self.file_model.setRootPath(CFG.users_dir)

        self.tree = QTreeView()
        self.tree.setModel(self.file_model)
        self.tree.setHeaderHidden(True)

        for columns_idx in range(1, self.file_model.columnCount()):
            self.tree.hideColumn(columns_idx)

        self.tree.setRootIndex(
            self.file_model.index(CFG.users_dir)
        )

        self.right_widget = QWidget()
        self.right_widget.setMinimumWidth(CFG.sidebar_min_width)

        self.right_layout = QVBoxLayout(self.right_widget)
        self.right_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_layout.addWidget(self.tree)
        self.right_layout.addWidget(self.create_btn)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.main_widget)
        self.splitter.addWidget(self.right_widget)
        
        self.splitter.setHandleWidth(CFG.splitter_width)
        self.splitter.setStyleSheet(CFG.splitter_style)
        self.splitter.setChildrenCollapsible(False)

        self.splitter.setSizes([
            CFG.default_frame_size[0]-CFG.sidebar_min_width,
            CFG.sidebar_min_width
        ])
        self.setCentralWidget(self.splitter)

    def refresh_users(self, changed_path=None):
        self.user_list.blockSignals(True)
        self.user_list.clear()
        self.user_list.addItems(os.listdir(CFG.users_dir))
        self.user_list.blockSignals(False)


class CreateUserPage(QMainWindow):
    def __init__(self):
        super().__init__()

        self.main_widget = QWidget()
        self.main_widget.setMinimumWidth(CFG.default_frame_size[0]//2)
        self.main_layout = QVBoxLayout(self.main_widget)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Enter new user name")
        self.input.setFixedSize(CFG.inputSize[0], CFG.inputSize[1])

        self.create_btn = QPushButton("Create user")
        self.create_btn.setMaximumWidth(CFG.button_width)
        self.create_btn.clicked.connect(self.create_user)
        self.input.returnPressed.connect(self.create_user)

        self.file_model = QFileSystemModel()
        self.file_model.setFilter(
            QDir.Filter.AllDirs |
            QDir.Filter.Files |
            QDir.Filter.NoDotAndDotDot
        )
        self.file_model.setRootPath(CFG.users_dir)

        self.tree = QTreeView()
        self.tree.setModel(self.file_model)
        self.tree.setHeaderHidden(True)

        for columns_idx in range(1, self.file_model.columnCount()):
            self.tree.hideColumn(columns_idx)

        self.tree.setRootIndex(
            self.file_model.index(CFG.users_dir)
        )

        self.right_widget = QWidget()
        self.right_widget.setMinimumWidth(CFG.sidebar_min_width)
        
        self.right_layout = QVBoxLayout(self.right_widget)
        self.right_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_layout.addWidget(self.tree)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.main_widget)
        self.splitter.addWidget(self.right_widget)
        
        self.splitter.setHandleWidth(CFG.splitter_width)
        self.splitter.setStyleSheet(CFG.splitter_style)
        self.splitter.setChildrenCollapsible(False)

        self.main_layout.addStretch()
        self.main_layout.addWidget(self.input)
        self.main_layout.addWidget(self.create_btn)
        self.main_layout.addStretch()
        self.main_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.splitter.setSizes([
            CFG.default_frame_size[0]-CFG.sidebar_min_width,
            CFG.sidebar_min_width
        ])
        self.setCentralWidget(self.splitter)

    def create_user(self):
        if self.input.text():
            new_user_name = self.input.text()
            new_user_dir = Path(CFG.users_dir) / new_user_name
            Path(new_user_dir).mkdir(parents=True)

            new_user_m_dir = Path(new_user_dir) / CFG.models_dir
            Path(new_user_m_dir).mkdir(parents=True)

            new_user_l_dir = Path(new_user_dir) / CFG.labels_dir
            Path(new_user_l_dir).mkdir(parents=True)

            self.input.clear()


class ImageLabel(QLabel):
    def __init__(self, pixmap: QPixmap):
        super().__init__()

        self.original_pixmap = pixmap

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        self.update_pixmap()

    def update_pixmap(self):
        scaled = self.original_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()


class HomePage(QWidget):
    def __init__(self):
        super().__init__()
        home_page_layout = QVBoxLayout(self)

        # WIDGET STACK
        stack = QStackedWidget()

        # CREATE PAGES
        num_page = 13
        pages = {}
        for i in range(num_page):
            label = ImageLabel(
                QPixmap(f":/resources/Slide{i+1}.PNG")
            )
            
            label.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding
            )

            pages[i] = QWidget()
            layout = QVBoxLayout(pages[i])
            layout.addWidget(label)

            stack.addWidget(pages[i])

        # NEXT PAGE BUTTON
        next_btn = QPushButton("Next page")
        next_btn.setFixedWidth(150)
        next_btn.clicked.connect(
            lambda: (
                stack.setCurrentIndex(
                    stack.currentIndex() + 1
                    if stack.currentIndex() < num_page - 1
                    else 0
                )
            )
        )

        # PREVIOUS PAGE BUTTON
        prev_btn = QPushButton("Previous page")
        prev_btn.setFixedWidth(150)
        prev_btn.clicked.connect(
            lambda: (
                stack.setCurrentIndex(
                    stack.currentIndex() - 1
                    if stack.currentIndex() > 0
                    else num_page - 1
                )
            )
        )
        
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(prev_btn)
        button_layout.addWidget(next_btn)
        button_layout.addStretch()

        home_page_layout.addWidget(stack)
        home_page_layout.addLayout(button_layout)


class ModulesWindow(QWidget):
    def __init__(self, user_name):
        super().__init__()

        self.user_name = user_name

        self.setWindowTitle("Hand Gesture Detector")

        mainLayout   = QVBoxLayout(self)
        bottomLayout = QHBoxLayout()

        # Buttons
        home_btn               = QPushButton("Home")
        module1_btn            = QPushButton("Single Sign")
        module2_btn            = QPushButton("Multi Sign")
        collect_module_btn     = QPushButton("Collect Data")
        train_model_module_btn = QPushButton("Train model")

        home_btn.clicked.connect(
            lambda: (
                mainWidget.setCurrentWidget(home_page)
            )
        )
        module1_btn.clicked.connect(
            lambda: (
                mainWidget.setCurrentWidget(module1_window)
            )
        )
        module2_btn.clicked.connect(
            lambda: (
                mainWidget.setCurrentWidget(module2_window)
            )
        )
        collect_module_btn.clicked.connect(
            lambda: (
                mainWidget.setCurrentWidget(collect_window)
            )
        )
        train_model_module_btn.clicked.connect(
            lambda: (
                mainWidget.setCurrentWidget(training_window)
            )
        )

        # Align buttons
        bottomLayout.addWidget(collect_module_btn)
        bottomLayout.addWidget(train_model_module_btn)
        bottomLayout.addWidget(home_btn)
        bottomLayout.addWidget(module1_btn)
        bottomLayout.addWidget(module2_btn)

        # Main window
        mainWidget = QStackedWidget()

        mainLayout.addWidget(mainWidget)
        mainLayout.addLayout(bottomLayout)

        home_page       = HomePage()
        module1_window  = Module1(self.user_name)
        module2_window  = Module2(self.user_name)
        collect_window  = CollectModule(self.user_name)
        training_window = TrainingModule(self.user_name)

        mainWidget.addWidget(home_page)
        mainWidget.addWidget(module1_window)
        mainWidget.addWidget(module2_window)
        mainWidget.addWidget(collect_window)
        mainWidget.addWidget(training_window)



# -------------------------------------------------------------
# MAIN WINDOW
# -------------------------------------------------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        Path(
            Path(CFG.users_dir) / CFG.default_user_dir
        ).mkdir(parents=True, exist_ok=True)

        shutil.copytree(
            CFG.models_dir,
            Path(CFG.users_dir) / CFG.default_user_dir / CFG.models_dir,
            dirs_exist_ok=True
        )

        shutil.copytree(
            CFG.labels_dir,
            Path(CFG.users_dir) / CFG.default_user_dir / CFG.labels_dir,
            dirs_exist_ok=True
        )

        self.stack = QStackedWidget()
        self.setWindowTitle("Hand Gesture Detector") # Title
        self.app_layout = QVBoxLayout(self)          # Layout

        self.user_name = ""

        self.create_user_page = CreateUserPage()

        self.select_user_page = SelectUserPage()
        self.select_user_page.select_btn.clicked.connect(self.select_user)
        self.select_user_page.create_btn.clicked.connect(
            lambda: (
                self.stack.setCurrentWidget(self.create_user_page)
            )
        )

        self.stack.addWidget(self.select_user_page)
        self.stack.addWidget(self.create_user_page)

        self.quit_button = QPushButton("Quit")
        self.quit_button.clicked.connect(self.quit_user)

        self.app_layout.addWidget(self.stack)
        self.app_layout.addWidget(self.quit_button)

    # Select user
    def select_user(self):
        self.user_name = self.select_user_page.user_list.currentText()
        if (
            not self.user_name or
            self.user_name not in os.listdir(CFG.users_dir)
        ):
            self.user_name = ""
            self.select_user_page.user_list.setCurrentText("Invalid user name")
        else:
            Path(Path(CFG.users_dir) / self.user_name / CFG.models_dir).mkdir(parents=True, exist_ok=True)
            Path(Path(CFG.users_dir) / self.user_name / CFG.labels_dir).mkdir(parents=True, exist_ok=True)

            self.modules_window = ModulesWindow(self.user_name)
            self.stack.addWidget(self.modules_window)
            self.stack.setCurrentWidget(self.modules_window)

        # Debug
        print("user name: ", self.user_name if self.user_name else "Invalid")

    # Quit user
    def quit_user(self):
        # Clear user name
        self.user_name = ""
        self.stack.setCurrentWidget(self.select_user_page)

        # Delete existing objects
        if hasattr(self, "modules_window"):
            self.stack.removeWidget(self.modules_window)
            del self.modules_window
        gc.collect()


        # Return to the first page (select user)
        self.stack.setCurrentWidget(self.select_user_page)

        # Debug
        print("user name cleared")


def main():
    app = QApplication(sys.argv)

    window = MainWindow()
    window.setWindowIcon(QIcon(":/resources/icon.ico"))
    window.resize(1200, 700)
    window.show()

    app.exec()

if __name__=="__main__":
    main()