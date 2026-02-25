import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template
from flask_socketio import SocketIO
from mappo import train_mappo_live

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# 🔥 GLOBAL TRAINING CONTROL
training_active = False


@app.route("/")
def home():
    return render_template("home.htm")


@socketio.on("start_training")
def handle_training(data):
    global training_active

    grid_size = int(data["grid_size"])
    num_drones = int(data["num_drones"])
    episodes = int(data["episodes"])

    print("New training request received")

    # 🔥 Stop previous training
    training_active = False

    # Small delay to allow previous loop to exit
    socketio.sleep(0.2)

    # 🔥 Activate new training
    training_active = True

    socketio.start_background_task(
        train_mappo_live,
        grid_size,
        num_drones,
        episodes,
        socketio,
        lambda: training_active
    )


if __name__ == "__main__":
    socketio.run(app, debug=True)
