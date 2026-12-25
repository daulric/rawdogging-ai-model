use std::process::Command;

pub fn current_time_str() -> String {
    if let Ok(output) = Command::new("date").arg("+%I:%M %p, %A %b %d").output() {
        if output.status.success() {
            let s = String::from_utf8_lossy(&output.stdout).trim().to_lowercase();
            if !s.is_empty() {
                return s;
            }
        }
    }
    
   return "unknown time".to_string()
}
