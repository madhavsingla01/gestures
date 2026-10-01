from gestures import Camera, VisionConfig, HandModel, VisionPipeline, GesturePack, enable_file_logging, OverlayManager, TextComponent, DynamicTextComponent
# 1. Import specific gestures from the packs!
from gestures.packs.hand.static import THUMBS_UP, PEACE_SIGN, OK_SIGN, LOVE_YOU
from gestures.packs.hand.numbers import ONE, TWO, THREE
from gestures.packs.hand.alphabets.asl import A, B, C
from gestures.packs.hand.mudras.basic import PATAKA, MUSHTI, SIKHARA

def main():
    hand_config = VisionConfig(
        landmark=True,
        connections=True,
        bbox=False,
        gesture=True,
        annotations=True,
        max_objects=2,
    )
    last_action = "None"


    my_custom_pack = GesturePack("My Favorites", [
        THUMBS_UP, PEACE_SIGN, OK_SIGN, LOVE_YOU,
    ])

    hand_model = HandModel(
        config=hand_config,
        gesture_pack=my_custom_pack
    )

    pipeline = VisionPipeline(models={"hand": hand_model})
    cam = Camera(width=640, height=480)

    # --- Setup Event System ---
    from gestures.core.events import GestureState
    def handle_gesture_event(event):
        nonlocal last_action
        last_action = f"[Hand {event.track_id}] {event.gesture_name} : {event.state.name}"
        print(f"🔥 Event Fired: {last_action}")

    # Listen for gestures starting or ending!
    hand_model.events.on_any(GestureState.STARTED, handle_gesture_event)
    hand_model.events.on_any(GestureState.ENDED, handle_gesture_event)

    # --- Setup Custom Overlay Manager ---
    overlay = OverlayManager()
    
    # 1. Add static text that never changes
    overlay.add(TextComponent("AI Gesture Engine v2.0", x=20, y=40, scale=0.8, color="red"))
    
    # 2. Add dynamic text that queries a state variable every frame!
    overlay.add(DynamicTextComponent(lambda: f"Last Action: {last_action}", x=20, y=80, scale=0.6, color="gray"))

    def custom_processor(frame):
        # Pipeline accepts both Frame objects and raw numpy arrays!
        output = pipeline.process_frame(frame)
        
        # Apply all static and dynamic overlays in one go!
        output = overlay.draw(output)
        return output

    print("Starting camera...")
    cam.run(process_fn=custom_processor)


if __name__ == "__main__":
    main()
