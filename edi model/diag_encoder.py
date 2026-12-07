import tensorflow as tf
import how2sign_data as data
from signsetu_model import SignSetuModel
from signsetu_train import validation_step, BEST_MODEL_PATH

val_x, val_y = data.load_split("validation")
val_ds = data.make_tf_dataset(val_x[:32], val_y[:32], training=False)

model = SignSetuModel()
model([tf.zeros((1, 20, data.FEATURES)), tf.zeros((1, 5), dtype=tf.int32)], training=False)
model.load_weights(BEST_MODEL_PATH)

def eval_mode(mode):
    loss_sum, tok_sum = 0.0, 0.0
    for kp, dec_in, targ in val_ds:
        if mode == "zero":
            kp = tf.zeros_like(kp)
        elif mode == "shuffle":
            kp = tf.random.shuffle(kp)
        l, t, _ = validation_step(model, kp, dec_in, targ)
        loss_sum += float(l.numpy())
        tok_sum += float(t.numpy())
    return loss_sum / max(tok_sum, 1.0)

print(f"Real inputs loss    : {eval_mode('real'):.4f}")
print(f"Zeroed inputs loss  : {eval_mode('zero'):.4f}")
print(f"Shuffled inputs loss: {eval_mode('shuffle'):.4f}")
