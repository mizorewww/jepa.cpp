include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(FILES include/jepa.h include/jepa-plan.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS jepa
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(JEPA_TOOLS)
    install(TARGETS jepa-info jepa-cli jepa-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# Let the installed CLI and its dependencies locate sibling libraries after relocation.
if(UNIX AND BUILD_SHARED_LIBS)
    if(APPLE)
        set(origin "@loader_path")
    else()
        set(origin "$ORIGIN")
    endif()
    set_property(TARGET jepa PROPERTY INSTALL_RPATH "${origin}")
    if(JEPA_TOOLS)
        file(RELATIVE_PATH relative_libdir "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
        set_target_properties(jepa-info jepa-cli jepa-bench PROPERTIES
            INSTALL_RPATH "${origin}/${relative_libdir}")
    endif()
endif()

if(BUILD_SHARED_LIBS)
    set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/jepa")
    configure_package_config_file(cmake/jepa-config.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/jepa-config.cmake"
        INSTALL_DESTINATION "${config_dir}"
        PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_BINDIR)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/jepa-config.cmake" DESTINATION ${config_dir})
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/jepa-config-version.cmake"
        VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMajorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/jepa-config-version.cmake" DESTINATION ${config_dir})
endif()

if(UNIX AND BUILD_SHARED_LIBS AND JEPA_TOOLS)
    install(FILES README.md DESTINATION "${CMAKE_INSTALL_DOCDIR}")
    install(FILES "${ggml_SOURCE_DIR}/LICENSE" DESTINATION "${CMAKE_INSTALL_DOCDIR}"
            RENAME ggml-LICENSE)
    set(CPACK_GENERATOR TGZ)
    set(CPACK_PACKAGE_CHECKSUM SHA256)
    set(CPACK_PACKAGE_DIRECTORY "${CMAKE_BINARY_DIR}/packages")
    set(CPACK_PACKAGE_FILE_NAME "jepa-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
    include(CPack)
endif()
