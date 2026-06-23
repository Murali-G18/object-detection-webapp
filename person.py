import cv2
import numpy as np
import face_recognition
import os
import pandas as pd
from datetime import datetime
import time

class AttendanceSystem:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.attendance_records = {}
        self.load_known_faces()
        
    def load_known_faces(self):
        """Load known faces from the dataset folder"""
        dataset_path = "person_dataset"
        
        if not os.path.exists(dataset_path):
            os.makedirs(dataset_path)
            print(f"Created {dataset_path} directory. Please add person images there.")
            return
        
        for person_name in os.listdir(dataset_path):
            person_path = os.path.join(dataset_path, person_name)
            
            if os.path.isdir(person_path):
                for image_file in os.listdir(person_path):
                    if image_file.endswith(('.jpg', '.jpeg', '.png')):
                        image_path = os.path.join(person_path, image_file)
                        image = face_recognition.load_image_file(image_path)
                        
                        # Try to find face encodings
                        face_encodings = face_recognition.face_encodings(image)
                        
                        if len(face_encodings) > 0:
                            self.known_face_encodings.append(face_encodings[0])
                            self.known_face_names.append(person_name)
                            print(f"Loaded {person_name} from {image_file}")
                        else:
                            print(f"No face found in {image_path}")
        
        print(f"Loaded {len(self.known_face_names)} known face(s)")
    
    def mark_attendance(self, name):
        """Mark attendance for a recognized person"""
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        
        if name not in self.attendance_records:
            self.attendance_records[name] = {
                "date": date_str,
                "first_seen": time_str,
                "last_seen": time_str,
                "duration": 0
            }
            print(f"Attendance marked for {name} at {time_str}")
        else:
            # Update last seen time
            last_time = datetime.strptime(self.attendance_records[name]["last_seen"], "%H:%M:%S")
            current_time = datetime.strptime(time_str, "%H:%M:%S")
            time_diff = (current_time - last_time).seconds
            
            # Only update if at least 5 seconds have passed
            if time_diff >= 5:
                self.attendance_records[name]["last_seen"] = time_str
                self.attendance_records[name]["duration"] += time_diff
                print(f"Updated attendance for {name} at {time_str}")
    
    def save_attendance(self):
        """Save attendance records to a CSV file"""
        if not self.attendance_records:
            print("No attendance records to save")
            return
        
        df = pd.DataFrame.from_dict(self.attendance_records, orient='index')
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'Name'}, inplace=True)
        
        filename = f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        print(f"Attendance saved to {filename}")
        return filename
    
    def run_recognition(self):
        """Run the face recognition on webcam feed"""
        if not self.known_face_encodings:
            print("No known faces loaded. Please add images to the person_dataset directory.")
            return
        
        # Initialize webcam
        video_capture = cv2.VideoCapture(0)
        
        if not video_capture.isOpened():
            print("Error: Could not open webcam")
            return
        
        process_this_frame = True
        print("Starting recognition. Press 'q' to quit and save attendance.")
        
        try:
            while True:
                # Grab a single frame of video
                ret, frame = video_capture.read()
                
                if not ret:
                    print("Error: Failed to capture image")
                    break
                
                # Only process every other frame to save time
                if process_this_frame:
                    # Resize frame for faster processing
                    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                    
                    # Convert BGR to RGB (face_recognition uses RGB)
                    rgb_small_frame = small_frame[:, :, ::-1]
                    
                    # Find all faces and face encodings in the current frame
                    face_locations = face_recognition.face_locations(rgb_small_frame)
                    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                    
                    face_names = []
                    for face_encoding in face_encodings:
                        # See if the face is a match for the known face(s)
                        matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
                        name = "Unknown"
                        
                        # Use the known face with the smallest distance to the new face
                        face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                        if len(face_distances) > 0:
                            best_match_index = np.argmin(face_distances)
                            if matches[best_match_index]:
                                name = self.known_face_names[best_match_index]
                                self.mark_attendance(name)
                        
                        face_names.append(name)
                
                process_this_frame = not process_this_frame
                
                # Display the results
                for (top, right, bottom, left), name in zip(face_locations, face_names):
                    # Scale back up face locations since the frame was scaled down
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4
                    
                    # Draw a box around the face
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    
                    # Draw a label with a name below the face
                    cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
                    font = cv2.FONT_HERSHEY_DUPLEX
                    cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
                
                # Display the resulting image
                cv2.imshow('Attendance System', frame)
                
                # Hit 'q' on the keyboard to quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Small delay to prevent high CPU usage
                time.sleep(0.1)
        
        finally:
            # Release handle to the webcam
            video_capture.release()
            cv2.destroyAllWindows()
            
            # Save attendance records
            self.save_attendance()

# Create dataset directory structure if it doesn't exist
def setup_dataset():
    dataset_path = "person_dataset"
    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)
        print(f"Created {dataset_path} directory.")
        print("Please add subdirectories for each person with their images.")
        print("Example: person_dataset/John_Doe/john_photo1.jpg")

if __name__ == "__main__":
    setup_dataset()
    
    # Create and run the attendance system
    attendance_system = AttendanceSystem()
    attendance_system.run_recognition()