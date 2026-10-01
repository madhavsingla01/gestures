import cv2
from gestures import Camera, VisionConfig, HandModel, VisionPipeline, OverlayManager, DynamicTextComponent
from gestures.gesture.classifier import RuleBasedClassifier
from gestures.packs.base import GesturePack, GestureDefinition

# -------------------------------------------------------------------------
# WHAT DOES FEATURE EXTRACTOR DO?
# It takes the raw 3D dots (landmarks) and turns them into math: 
# It calculates speed (velocity) over time, and distances between fingers.
#
# WHAT DOES CLASSIFIER DO?
# It looks at that math, and applies RULES to give it a name like "FAST_MOVE"
# -------------------------------------------------------------------------

# 1. Define our CUSTOM RULES using the FeatureExtractor's output!
def is_moving_fast(features):
    # FeatureExtractor calculated velocity for us automatically!
    return features.velocities.get("wrist_speed", 0) > 0.15

def is_pinching(features):
    # FeatureExtractor calculated spatial distance for us automatically!
    return features.distances.get("thumb_to_index", 1.0) < 0.05

# 2. Create the Classifier using our rules
my_classifier = RuleBasedClassifier({
    "FAST_MOVE": is_moving_fast,
    "PINCH": is_pinching
})

# 3. Create a GesturePack to handle WHAT TO DO when the classifier fires
def on_fast_move():
    print("🔥 WHOA! You moved your hand really fast! 🔥")

def on_pinch():
    print("🤏 Pinch detected!")

my_pack = GesturePack("test_pack", [
    GestureDefinition("FAST_MOVE", detect=lambda lm, fs: False, on_detect=on_fast_move),
    GestureDefinition("PINCH", detect=lambda lm, fs: False, on_detect=on_pinch)
])

def main():
    config = VisionConfig(landmark=True, gesture=True)

    # 4. Pass the classifier and pack to HandModel!
    # How it works under the hood: 
    #   A) Pulls raw landmarks
    #   B) Pushes to FeatureExtractor -> gets `Features` (math/speed)
    #   C) Pushes to my_classifier -> gets a string label (e.g. "FAST_MOVE")
    #   D) Looks up label in my_pack -> calls `on_fast_move()`
    hand_model = HandModel(config=config, classifier=my_classifier, gesture_pack=my_pack)
    
    pipeline = VisionPipeline(models={"hand": hand_model})
    overlay = OverlayManager()
    
    # Let's show the live velocity on screen to see FeatureExtractor in action!
    last_speed = 0.0
    overlay.add(DynamicTextComponent(lambda: f"Wrist Speed: {last_speed:.3f}", x=20, y=50, scale=0.8, color="cyan"))

    def custom_processor(frame):
        nonlocal last_speed
        results = pipeline.process(frame)
        hand_res = results.get("hand")
        
        # Grab the features calculated by FeatureExtractor for the first hand to show on the UI!
        if hand_res and hand_res.features and len(hand_res.features) > 0:
            feats = hand_res.features[0]
            last_speed = feats.velocities.get("wrist_speed", 0.0)
        
        # Extract image for drawing (Frame object has .image, raw numpy is just itself)
        img = frame.image if hasattr(frame, 'image') else frame
        img = pipeline.draw(img, results)
        return overlay.draw(img)

    print("Starting camera... Wave your hand fast, or pinch your fingers!")
    Camera().run(process_fn=custom_processor)

if __name__ == "__main__":
    main()
