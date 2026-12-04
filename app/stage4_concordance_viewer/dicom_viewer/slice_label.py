from PyQt5.QtWidgets import QLabel
from PyQt5.QtGui import QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PyQt5 import QtCore
from PyQt5.QtCore import Qt, pyqtSignal
import numpy as np
import cv2


class SliceLabel(QLabel):

    mpsignal = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMinimumSize(1, 1)
        self.setMouseTracking(False)
        self.image = None
        self.processedImage = None
        self.imgr, self.imgc = None, None
        self.imgpos_x, self.imgpos_y = None, None
        self.crosscenter = [0, 0]
        self.type = 'general'
        self.slice_loc = [0, 0, 0]
        self.slice_loc_restore = [0, 0, 0]
        self.mousein = False
        self._square_rect = QtCore.QRect()

    def _get_square_rect(self):
        w = max(1, self.width())
        h = max(1, self.height())
        s = min(w, h)
        x = (w - s) // 2
        y = (h - s) // 2
        return QtCore.QRect(x, y, s, s)

    def _update_square_rect(self):
        self._square_rect = self._get_square_rect()

    def _image_ready(self):
        return self.processedImage is not None and self.imgc is not None and self.imgr is not None

    def _event_to_image_pos(self, event):
        if not self._image_ready():
            return None
        rect = self._get_square_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return None
        x = event.x() - rect.x()
        y = event.y() - rect.y()
        if x < 0 or y < 0 or x >= rect.width() or y >= rect.height():
            return None
        img_x = int(x * self.imgc / rect.width())
        img_y = int(y * self.imgr / rect.height())
        img_x = max(0, min(self.imgc - 1, img_x))
        img_y = max(0, min(self.imgr - 1, img_y))
        return img_x, img_y, x + rect.x(), y + rect.y()

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)

        pos = self._event_to_image_pos(event)
        if pos is None:
            return

        if not self.mousein:
            self.slice_loc_restore = self.slice_loc.copy()
            self.mousein = True

        img_x, img_y, draw_x, draw_y = pos
        changed = (img_x != self.imgpos_x) or (img_y != self.imgpos_y) or (int(draw_x) != self.crosscenter[0]) or (int(draw_y) != self.crosscenter[1])
        self.imgpos_x, self.imgpos_y = img_x, img_y
        self.crosscenter[0] = int(draw_x)
        self.crosscenter[1] = int(draw_y)

        if self.type == 'axial':
            self.slice_loc[0:2] = self.imgpos_x, self.imgpos_y
        elif self.type == 'sagittal':
            self.slice_loc[1:3] = self.imgpos_x, max(0, self.imgr - 1 - self.imgpos_y)
        elif self.type == 'coronal':
            self.slice_loc[0] = self.imgpos_x
            self.slice_loc[2] = max(0, self.imgr - 1 - self.imgpos_y)
        if changed:
            self.update()

    def leaveEvent(self, event):
        self.mousein = False
        self.slice_loc = self.slice_loc_restore.copy()
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        pos = self._event_to_image_pos(event)
        if pos is None:
            return

        self.imgpos_x, self.imgpos_y, draw_x, draw_y = pos
        self.crosscenter[0] = int(draw_x)
        self.crosscenter[1] = int(draw_y)
        self.mpsignal.emit(self.type)
        self.slice_loc_restore = self.slice_loc.copy()
        self.update()

    def resizeEvent(self, event):
        self._update_square_rect()
        super().resizeEvent(event)
        if self.processedImage is not None:
            self.display_image(1)


    def clear_to_black(self):
        self.image = None
        self.processedImage = None
        self.imgr, self.imgc = None, None
        self.imgpos_x, self.imgpos_y = None, None
        self.crosscenter = [0, 0]
        self.slice_loc = [0, 0, 0]
        canvas = QPixmap(max(1, self.width()), max(1, self.height()))
        canvas.fill(Qt.black)
        self.setPixmap(canvas)
        self.setText("")
        self.update()

    def display_image(self, window=1):
        if self.processedImage is None:
            self.clear()
            return

        image = np.require(self.processedImage, np.uint8, 'C')
        self.imgr, self.imgc = image.shape[0:2]
        self._update_square_rect()
        rect = self._square_rect
        if rect.width() <= 0 or rect.height() <= 0:
            return

        if len(image.shape) == 2:
            resized = cv2.resize(image, (rect.width(), rect.height()), interpolation=cv2.INTER_NEAREST)
            qimg = QImage(resized.data, rect.width(), rect.height(), resized.strides[0], QImage.Format_Grayscale8).copy()
        else:
            resized = cv2.resize(image, (rect.width(), rect.height()), interpolation=cv2.INTER_NEAREST)
            if resized.shape[2] == 4:
                qimg = QImage(resized.data, rect.width(), rect.height(), resized.strides[0], QImage.Format_RGBA8888).copy()
            else:
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                qimg = QImage(rgb.data, rect.width(), rect.height(), rgb.strides[0], QImage.Format_RGB888).copy()

        # Hot path — runs on every wheel notch in window 1's slice viewer.
        # The widget's QSS already paints the background black, and
        # AlignCenter letterboxes the square image inside the (possibly
        # non-square) widget bounds, so we don't need a widget-sized canvas
        # with a QPainter step. setPixmap triggers the repaint that draws
        # crosshairs in paintEvent — no explicit self.update() needed.
        self.setPixmap(QPixmap.fromImage(qimg))
        self.setAlignment(QtCore.Qt.AlignCenter)

    def paintEvent(self, event):
        super().paintEvent(event)
        loc = QFont()
        loc.setPixelSize(10)
        loc.setBold(True)
        loc.setItalic(True)
        loc.setPointSize(15)

        painter = QPainter(self)
        rect = self._get_square_rect()

        if self.pixmap() is not None:
            painter.setPen(QPen(Qt.magenta, 2))
            painter.setFont(loc)
            painter.drawText(5, self.height() - 5, 'x = %3d  ,  y = %3d  ,  z = %3d' % (self.slice_loc[0], self.slice_loc[1], self.slice_loc[2]))

            cx = int(max(rect.left(), min(rect.right(), self.crosscenter[0])))
            cy = int(max(rect.top(), min(rect.bottom(), self.crosscenter[1])))

            if self.type == 'axial':
                painter.setPen(QPen(Qt.red, 2))
                painter.drawLine(cx, rect.top(), cx, rect.bottom())
                painter.setPen(QPen(Qt.cyan, 2))
                painter.drawLine(rect.left(), cy, rect.right(), cy)
                painter.setPen(QPen(Qt.yellow, 4))
                painter.drawPoint(cx, cy)

            elif self.type == 'sagittal':
                painter.setPen(QPen(Qt.cyan, 2))
                painter.drawLine(cx, rect.top(), cx, rect.bottom())
                painter.setPen(QPen(Qt.yellow, 2))
                painter.drawLine(rect.left(), cy, rect.right(), cy)
                painter.setPen(QPen(Qt.red, 4))
                painter.drawPoint(cx, cy)

            elif self.type == 'coronal':
                painter.setPen(QPen(Qt.red, 2))
                painter.drawLine(cx, rect.top(), cx, rect.bottom())
                painter.setPen(QPen(Qt.yellow, 2))
                painter.drawLine(rect.left(), cy, rect.right(), cy)
                painter.setPen(QPen(Qt.cyan, 4))
                painter.drawPoint(cx, cy)

        painter.end()
