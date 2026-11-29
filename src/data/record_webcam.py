import cv2, time, os, sys

# Receive person ID from terminal (example: python src\data\record_webcam.py p01)
person = sys.argv[1] if len(sys.argv) > 1 else "p01" 

# Map keys to behavior labels
labels = {
    ord('1'): 'focused', 
    ord('2'): 'looking_away',
    ord('3'): 'head_down', 
    ord('4'): 'phone'
}

cur, last = None, 0

# Create directories automatically if they do not exist
for l in labels.values(): 
    os.makedirs(f'data/webcam/{l}', exist_ok=True)

# Open the camera
cap = cv2.VideoCapture(0)

while True:
    ok, f = cap.read()
    f = cv2.flip(f,1)
    if not ok: 
        print("Failed to read frame from camera!")
        break
    
    # Read pressed key (with 25ms delay for faster response)
    k = cv2.waitKey(25) & 0xFF 
    
    if k in labels: 
        cur = labels[k]
        
    # Exit by pressing '0', 'q', or 'Q'
    if k == ord('q') or k == ord('Q') or k == ord('0'): 
        print("Recording stopped by user request.")
        break
        
    # Capture and save an image every half second if a state is active
    if cur and time.time() - last > 0.5:
        filename = f'data/webcam/{cur}/{person}_{int(time.time()*1000)}.jpg'
        cv2.imwrite(filename, f)
        last = time.time()
        
    # Write the current state on the live video feed
    cv2.putText(f, f"State: {str(cur)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('rec', f)

# Safely release camera and destroy windows upon exiting
cap.release()
cv2.destroyAllWindows()