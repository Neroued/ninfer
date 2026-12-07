set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(NINFER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on first-party targets" OFF)

find_program(NINFER_CCACHE ccache)
if(NINFER_CCACHE)
  foreach(language IN ITEMS C CXX)
    if(NOT DEFINED CMAKE_${language}_COMPILER_LAUNCHER)
      set(CMAKE_${language}_COMPILER_LAUNCHER "${NINFER_CCACHE}")
    endif()
  endforeach()
endif()

# Apply compiler warnings to any first-party library or executable target.
function(ninfer_apply_warnings target)
  target_compile_options("${target}" PRIVATE
    "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>")
  if(NINFER_GPU_BACKEND STREQUAL "CUDA")
    target_compile_options("${target}" PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
  endif()
  if(NINFER_WARNINGS_AS_ERRORS)
    target_compile_options("${target}" PRIVATE
      "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-Werror>"
      "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Werror>")
    if(NINFER_GPU_BACKEND STREQUAL "CUDA")
      target_compile_options("${target}" PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>")
    endif()
  endif()
endfunction()

# Recursively verify that a target's link closure never pulls in forbidden dependencies.
function(_ninfer_collect_link_deps target out_var visited_var)
  if(NOT TARGET "${target}")
    return()
  endif()
  list(FIND "${visited_var}" "${target}" _idx)
  if(NOT _idx EQUAL -1)
    return()
  endif()
  list(APPEND "${visited_var}" "${target}")
  set(_props LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
  foreach(_prop IN LISTS _props)
    get_target_property(_libs "${target}" "${_prop}")
    if(_libs)
      foreach(_lib IN LISTS _libs)
        # Strip generator expressions if simple, skip non-targets.
        string(REGEX REPLACE "^\\$<LINK_ONLY:([^>]+)>$" "\\1" _clean "${_lib}")
        if(TARGET "${_clean}")
          list(APPEND "${out_var}" "${_clean}")
          _ninfer_collect_link_deps("${_clean}" "${out_var}" "${visited_var}")
        endif()
      endforeach()
    endif()
  endforeach()
  set("${out_var}" "${${out_var}}" PARENT_SCOPE)
  set("${visited_var}" "${${visited_var}}" PARENT_SCOPE)
endfunction()

function(ninfer_assert_no_link_dependency target)
  set(_all_deps "")
  set(_visited "")
  _ninfer_collect_link_deps("${target}" _all_deps _visited)
  list(REMOVE_DUPLICATES _all_deps)
  foreach(_forbidden IN LISTS ARGN)
    list(FIND _all_deps "${_forbidden}" _found)
    if(NOT _found EQUAL -1)
      message(FATAL_ERROR "Link boundary violation: target '${target}' transitively links forbidden dependency '${_forbidden}'")
    endif()
  endforeach()
endfunction()
