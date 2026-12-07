import tensorflow as tf
import how2sign_data as data
import signsetu_model
from signsetu_train import train_step

signsetu_model.DROPOUT = 0.0

train_x, train_y = data.load_split("train")
sub_x, sub_y = train_x[:20], train_y[:20]
ds = data.make_tf_dataset(sub_x, sub_y, training=True)

model = signsetu_model.SignSetuModel()
model([tf.zeros((1, 20, data.FEATURES)), tf.zeros((1, 5), dtype=tf.int32)], training=False)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)

for epoch in range(1, 251):
    loss_sum, tok_sum, corr_sum = 0.0, 0.0, 0.0
    for kp, dec_in, targ in ds:
        l, t, c = train_step(model, optimizer, kp, dec_in, targ)
        loss_sum += float(l.numpy())
        tok_sum += float(t.numpy())
        corr_sum += float(c.numpy())
    if epoch % 25 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Loss: {loss_sum/tok_sum:.4f} | Token Acc: {corr_sum/tok_sum:.2%}")

print("\n--- GREEDY DECODE CHECK (FIRST 5 CLIPS) ---")
for i in range(5):
    kp = tf.expand_dims(sub_x[i], 0)
    tokens = [data.BOS_ID]
    for _ in range(40):
        dec_in = tf.constant([tokens], dtype=tf.int32)
        logits = model([kp, dec_in], training=False)
        next_id = int(tf.argmax(logits[0, -1]).numpy())
        if next_id == data.EOS_ID:
            break
        tokens.append(next_id)
    ref = data.tokenizer.decode([int(x) for x in sub_y[i] if x not in (data.PAD_ID, data.BOS_ID, data.EOS_ID)])
    pred = data.tokenizer.decode([t for t in tokens if t not in (data.PAD_ID, data.BOS_ID, data.EOS_ID)])
    print(f"\nClip {i+1}")
    print(f"  REF : {ref}")
    print(f"  PRED: {pred}")
