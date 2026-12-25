from pathlib import Path
from typing import Any

import keras


def build_model(
    image_shape=(128, 128, 1),
    crack_features=3,
    learning_rate=1e-3,
    dense_units=128,
    dropout_rate=0.2,
    weight_decay=1e-4,  # <--- 新增權重衰減參數 (預設 1e-4)
):
    """Build a two-input CNN + CrackDect feature-fusion regression model with AdamW."""
    from keras import layers

    image_input = keras.Input(shape=image_shape, name="image")
    crack_input = keras.Input(shape=(crack_features,), name="crack_features")

    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(image_input)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Concatenate()([x, crack_input])
    x = layers.BatchNormalization()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    # 只學「下一張 - 目前」的變化量。零初始化代表訓練起點就等於 baseline
    delta = layers.Dense(1, kernel_initializer="zeros", bias_initializer="zeros")(x)
    current_density = crack_input[:, :1]  # 與標籤同單位：密度 x density_scale
    output = layers.Add(name="next_crack_density")([current_density, delta])

    model = keras.Model(
        inputs=[image_input, crack_input],
        outputs=output,
        name="twli_cnn_feature_fusion",
    )

    # ===== 使用 AdamW + 權重衰減 + 梯度裁切 =====
    optimizer = keras.optimizers.AdamW(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        clipnorm=1.0,  # 雙重保險：限制單步梯度不得超過 1.0
    )

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_model(
    model,
    train_data,
    validation_data=None,
    epochs=50,
    batch_size=16,
    callbacks=None,
    verbose=1,
):
    """Train model. train_data=(image_array, crack_array, label_array)."""
    x_img, x_crack, y = train_data
    validation = None
    if validation_data is not None:
        vx_img, vx_crack, vy = validation_data
        validation = ([vx_img, vx_crack], vy)

    return model.fit(
        [x_img, x_crack],
        y,
        validation_data=validation,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
        shuffle=True,  # 只打亂訓練批次；train/val/test 仍依時間切分
    )


def _resolve_model(model_path: Any):
    """Accept either a saved .keras path or an already-created Keras model."""
    if isinstance(model_path, keras.Model):
        return model_path

    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型檔案：{path}")
    return keras.models.load_model(path)


def validate_model(
    model_path,
    data,
    batch_size=16,
    verbose=0,
    return_predictions=False,
):
    """Evaluate a saved model path (or a model object) on held-out data.

    Args:
        model_path: Path to a saved Keras model, or an in-memory Keras model.
        data: (image_array, crack_array, label_array).
        return_predictions: Also return predictions when True.

    Returns:
        Metrics dictionary, or (metrics, predictions) if requested.
    """
    model = _resolve_model(model_path)
    x_img, x_crack, y = data
    values = model.evaluate(
        [x_img, x_crack],
        y,
        batch_size=batch_size,
        verbose=verbose,
        return_dict=True,
    )

    if not return_predictions:
        return values

    predictions = model.predict(
        [x_img, x_crack], batch_size=batch_size, verbose=verbose
    )
    return values, predictions