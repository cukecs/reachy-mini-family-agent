#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;

use commands::AppState;

#[cfg(windows)]
fn acquire_single_instance() -> bool {
    use windows_sys::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    let name: Vec<u16> = "Local\\ReachyAI_ControlConsole\0".encode_utf16().collect();
    unsafe {
        let handle = CreateMutexW(std::ptr::null(), 1, name.as_ptr());
        if handle.is_null() {
            return true;
        }
        // Intentionally leak the handle so the mutex lives for the entire process lifetime.
        GetLastError() != ERROR_ALREADY_EXISTS
    }
}

#[cfg(not(windows))]
fn acquire_single_instance() -> bool {
    true
}

#[cfg(windows)]
fn notify_already_running() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONINFORMATION, MB_OK};
    let title: Vec<u16> = "Reachy AI 控制台\0".encode_utf16().collect();
    let body: Vec<u16> = "Reachy AI 控制台已经在运行中。\0".encode_utf16().collect();
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            body.as_ptr(),
            title.as_ptr(),
            MB_OK | MB_ICONINFORMATION,
        );
    }
}

#[cfg(not(windows))]
fn notify_already_running() {}

fn main() {
    if !acquire_single_instance() {
        notify_already_running();
        return;
    }

    tauri::Builder::default()
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![
            commands::get_live_snapshot,
            commands::get_service_status,
            commands::run_script,
            commands::interrupt_speech,
            commands::send_remote_command,
            commands::load_all_config,
            commands::save_all_config,
            commands::open_external,
            commands::profiles_list,
            commands::profile_show,
            commands::profile_create,
            commands::profile_rename,
            commands::profile_delete,
            commands::profile_clear_biometrics,
            commands::profile_set_fact,
            commands::profile_delete_fact,
            commands::profile_capture_biometric,
            commands::read_log_tail,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Reachy AI Control");
}
