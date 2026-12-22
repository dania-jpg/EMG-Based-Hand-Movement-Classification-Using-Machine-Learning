int EMGPin = A1;  // The pin to read EMG signal
int EMGVal = 0;   // Variable to store EMG value
int movement[] = {0, 1, 2, 3, 4};  // Movement labels (0 to 4)
int currentMovement = 0; // Variable to track current movement
int repetitionCount = 0; // Count the repetitions of each movement

void setup() {
  Serial.begin(115200);  // Start serial communication at 115200 baud rate
  while (!Serial) {
    ; // Wait for the serial connection to establish
  }
  delay(2000);  // Allow time for the serial connection to initialize
  Serial.println("EMG_Value,Label"); // Header for the output
}

void loop() {
  for (currentMovement = 0; currentMovement < 5; currentMovement++) {  // Loop through movements (0 to 4)
    for (repetitionCount = 0; repetitionCount < 10; repetitionCount++) {  // Repeat 10 times
      Serial.print("Recording for Movement: ");
      Serial.print(currentMovement);
      Serial.print(", Repetition: ");
      Serial.println(repetitionCount + 1);

      int sampleCount = 0; // Counter for samples
      while (sampleCount < 400) {  // Collect exactly 400 samples
        EMGVal = analogRead(EMGPin);  // Read EMG value
        Serial.print(EMGVal);  // Print the EMG value
        Serial.print(",");
        Serial.println(currentMovement);  // Print the movement label
        sampleCount++;
        delay(5);  // 5 ms delay for 400 samples in 2 seconds (200 Hz)
      }

      // Rest for 5 seconds
      Serial.print("Resting period after Repetition: ");
      Serial.println(repetitionCount + 1);
      delay(5000);
    }
  }

  // Indicate completion of data recording
  Serial.println("Data recording for all movements and repetitions is complete.");

  // Halt the program
  while (1) {
    ;
  }
}
