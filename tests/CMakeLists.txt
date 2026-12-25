add_executable(hyacin_checks hyacin_checks.cpp)
target_link_libraries(hyacin_checks PRIVATE hyacin)

set(checks projection fit shared_energy gram_segments gram_selector lt_ownership)
if(USE_NCCL)
  find_package(Threads REQUIRED)
  target_link_libraries(hyacin_checks PRIVATE Threads::Threads)
  list(APPEND checks distributed)
endif()

foreach(check IN LISTS checks)
  add_test(NAME hyacin_${check} COMMAND hyacin_checks ${check})
  set_tests_properties(hyacin_${check} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endforeach()

foreach(check IN ITEMS single_column rank_caps energy_scan)
  foreach(truncate IN ITEMS 0 1)
    add_test(NAME hyacin_${check}_${truncate} COMMAND hyacin_checks ${check})
    set_tests_properties(hyacin_${check}_${truncate} PROPERTIES
      ENVIRONMENT "HYACIN_QRCP_TRUNCATE_RANK=${truncate}"
      SKIP_RETURN_CODE 77 TIMEOUT 300)
  endforeach()
endforeach()
