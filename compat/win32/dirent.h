#pragma once
// Only /proc is ever scanned with these; it does not exist on Windows, so opendir always reports "not found".
#include <cerrno>
struct dirent {
  unsigned char d_type;
  char d_name[260];
};
struct DIR;
#define DT_DIR 4
inline DIR *opendir(const char *) { errno = ENOENT; return nullptr; }
inline dirent *readdir(DIR *) { return nullptr; }
inline int closedir(DIR *) { return 0; }
