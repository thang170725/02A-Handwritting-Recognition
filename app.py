from keras.datasets import mnist
from keras.layers import Input, Conv2D, MaxPool2D, Flatten, Dense
from keras.models import Model
import numpy as np
import cv2

# ===== ROI CONFIG =====
ROI_TOP = 50
ROI_BOTTOM = 150
ROI_LEFT = 50
ROI_RIGHT = 150

# ================= MODEL =================
class HandwritingRecognition:
    def __init__(self):
        (self.X_train, self.y_train), _ = mnist.load_data()

        self.X_train = self.X_train / 255.0
        self.X_train = self.X_train.reshape(-1, 28, 28, 1)

        self.model = self.build_model()

    def build_model(self):
        inputs = Input(shape=(28, 28, 1))
        x = Conv2D(32, 3, activation='relu')(inputs)
        x = MaxPool2D(2)(x)
        x = Conv2D(64, 3, activation='relu')(x)
        x = MaxPool2D(2)(x)
        x = Flatten()(x)
        x = Dense(128, activation='relu')(x)
        outputs = Dense(10, activation='softmax')(x)

        return Model(inputs, outputs)

    def train(self):
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        self.model.fit(self.X_train, self.y_train, epochs=5, batch_size=32)

    def preprocess(self, canvas):
        # lấy vùng ROI
        roi = canvas[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]

        # resize về 28x28
        img = cv2.resize(roi, (28, 28))

        # normalize
        img = img / 255.0

        return img.reshape(1, 28, 28, 1), img

    def predict(self, canvas):
        img_input, img_display = self.preprocess(canvas)

        pred = self.model.predict(img_input)
        return np.argmax(pred), img_display


# ================= DRAW APP =================
drawing = False
canvas = np.zeros((200, 200), dtype=np.uint8)
prediction_text = ""
preview_img = np.zeros((28, 28))


def draw(event, x, y, flags, param):
    global drawing, canvas

    if event == cv2.EVENT_LBUTTONDOWN:
        # CLEAR button
        if 10 <= x <= 110 and 10 <= y <= 50:
            canvas[:] = 0
            return
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.circle(canvas, (x, y), 2, 255, -1)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False


def run_app(model_obj):
    global canvas, prediction_text, preview_img

    cv2.namedWindow("Draw")
    cv2.setMouseCallback("Draw", draw)

    while True:
        display = canvas.copy()

        # ===== DRAW ROI BOX =====
        cv2.rectangle(display,
                      (ROI_LEFT, ROI_TOP),
                      (ROI_RIGHT, ROI_BOTTOM),
                      255, 2)

        cv2.putText(display, "Draw here",
                    (ROI_LEFT, ROI_TOP - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

        # ===== CLEAR BUTTON =====
        cv2.rectangle(display, (10, 10), (110, 50), 255, -1)
        cv2.putText(display, "CLEAR", (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)

        # ===== PREDICTION TEXT =====
        cv2.putText(display, f"Pred: {prediction_text}", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)

        # ===== SHOW MODEL INPUT (28x28) =====
        preview = (preview_img * 255).astype(np.uint8)
        preview = cv2.resize(preview, (56, 56))
        display[10:66, 130:186] = preview

        cv2.putText(display, "Model input",
                    (120, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)

        cv2.imshow("Draw", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            result, img_display = model_obj.predict(canvas)
            prediction_text = str(result)
            preview_img = img_display

    cv2.destroyAllWindows()


# ================= MAIN =================
if __name__ == "__main__":
    app = HandwritingRecognition()
    app.train()
    run_app(app)