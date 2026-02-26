/// Author: Zeynep Delal Mutlu
/// February 2026
/// Best time for coffee prediction.
/// Model: Linear Regression

namespace myMLApp
{
    // The model will be learnt in this data format.
    public class CoffeeData
    {
        public float DayOfWeek { get; set; }     // Monday=1, Tuesday=2...
        public float WakeUpTime { get; set; }    // 07.00, 08.30 etc.
        public float MeetingCount { get; set; }  // 0, 1, 3, 5...
        public float TimeDifference { get; set; } // To be added to wakeup time
    }
}
